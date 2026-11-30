"""
Optim/point_cloud_utils.py: Dense point clouds from images and poses via triangulated RoMa v2 correspondences.
The approach follows the initialization proposed in EDGS (see https://arxiv.org/abs/2504.13204).
"""

import logging
from contextlib import contextmanager
from typing import Iterable

import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from CudaUtils.KNN3D import knn
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, KeyframePointCloud, TemporalPointCloud, View
from Logging import Logger
from Optim.Samplers.TorchLoader import get_ordered_dataloader

_ALLOW_DINOV3_LICENSED_CODE = True

if _ALLOW_DINOV3_LICENSED_CODE:
    from Thirdparty.RoMaV2 import RoMaV2


@contextmanager
def highest_matmul_precision():
    """Disables TF32 matmuls within the context as RoMa v2 requires full float32 precision."""
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def load_roma(setting: str) -> torch.nn.Module:
    """Loads the RoMa v2 dense matcher, weights are downloaded on first use."""
    if not _ALLOW_DINOV3_LICENSED_CODE:
        raise Framework.FrameworkError('dense point clouds require RoMa v2, whose weights are subject to the DINOv3 License (set _ALLOW_DINOV3_LICENSED_CODE = True to enable)')
    Logger.log_warning('RoMa v2 weights contain DINOv3 weights, which are subject to the DINOv3 License: https://ai.meta.com/resources/models-and-libraries/dinov3-license/')
    # romav2 installs an INFO-level console handler on import
    logging.getLogger('romav2').setLevel(logging.WARNING)
    return RoMaV2(RoMaV2.Cfg(setting=setting))


def select_views(views: list[View], n_references: int, n_neighbors: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Clusters camera poses into reference views via k-means and returns the indices of references (R) and their nearest neighbors (R, K)."""
    positions = torch.stack([view.position for view in views])
    positions = positions - positions.mean(dim=0)
    if (spread := positions.norm(dim=1).max()) < 1e-6:
        raise Framework.DatasetError('dense point clouds require a baseline between camera positions')
    features = torch.cat([positions / spread, torch.stack([view.forward for view in views])], dim=1)
    if n_references >= len(views):
        reference_indices = torch.arange(len(views), device=features.device)
    else:
        centroids = features[torch.randperm(len(views), device=features.device)[:n_references]]
        for _ in range(100):
            assignments = torch.cdist(features, centroids).argmin(dim=1)
            counts = torch.bincount(assignments, minlength=n_references)[:, None]
            sums = torch.zeros_like(centroids).index_add_(0, assignments, features)
            centroids = torch.where(counts > 0, sums / counts.clamp_min(1), centroids)
        reference_indices = torch.cdist(centroids, features).argmin(dim=1).unique()
    distances = torch.cdist(features[reference_indices], features)
    distances[torch.arange(len(reference_indices)), reference_indices] = torch.inf
    neighbor_indices = distances.topk(min(n_neighbors, len(views) - 1), dim=1, largest=False).indices
    return reference_indices, neighbor_indices


def triangulate(P_a: torch.Tensor, P_b: torch.Tensor, xy_a: torch.Tensor, xy_b: torch.Tensor) -> torch.Tensor:
    """Linear two-view triangulation (DLT) of correspondences (..., N, 2) in normalized camera coordinates given world-to-camera matrices (..., 3, 4)."""
    def dlt_rows(P: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        return xy[..., None] * P[..., None, 2:3, :] - P[..., None, :2, :]
    rows_a, rows_b = torch.broadcast_tensors(dlt_rows(P_a.double(), xy_a.double()), dlt_rows(P_b.double(), xy_b.double()))
    A = torch.nn.functional.normalize(torch.cat([rows_a, rows_b], dim=-2), dim=-1)  # row scaling improves conditioning
    # least squares solution for a homogeneous coordinate of one, degenerate systems are rejected by the subsequent reprojection check
    M, b = A[..., :3], -A[..., 3:]
    return torch.linalg.solve_ex(M.mT @ M, M.mT @ b).result[..., 0].float()


def reprojection_errors(view: View, points: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Returns the reprojection errors in pixels (N), infinite for points outside the view frustum."""
    xy_reprojected, _, in_frustum = view.project_points(points)
    return torch.where(in_frustum, (xy_reprojected - xy).norm(dim=-1), torch.inf)


def match_views(matcher: torch.nn.Module, reference: torch.Tensor, neighbors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Densely matches a reference image (3, H, W) to its neighbors; returns the warps (K, H, W, 2) in normalized coordinates and their
    overlap (K, H, W), zero where the warp leaves the neighbor image."""
    size = (matcher.H_lr, matcher.W_lr) if matcher.H_hr is None else (matcher.H_hr, matcher.W_hr)
    images = torch.cat([
        torch.nn.functional.interpolate(image[None], size=size, mode='bicubic', align_corners=False, antialias=True)
        for image in [reference, *neighbors]
    ])
    predictions = matcher.match(images[:1].repeat(len(neighbors), 1, 1, 1), images[1:])
    warps, overlap = predictions['warp_AB'], predictions['overlap_AB'].reshape(predictions['warp_AB'].shape[:3])
    return warps, torch.where((warps.abs() <= 1.0).all(dim=-1), overlap, 0.0)


def sample_image(image: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinearly samples an image (C, H, W) at normalized [-1, 1] coordinates uv (N, 2) -> (C, N)."""
    return torch.nn.functional.grid_sample(image[None], uv[None, None], mode='bilinear', align_corners=False)[0, :, 0]


def sample_warps(warps: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinearly samples warps (K, H, W, 2) at normalized [-1, 1] coordinates uv (N, 2) -> (K, N, 2)."""
    return torch.nn.functional.grid_sample(warps.permute(0, 3, 1, 2), uv[None, None].expand(warps.shape[0], -1, -1, -1), mode='bilinear', align_corners=False)[:, :, 0].permute(0, 2, 1)


def triangulate_queries(reference: View, neighbors: list[View], uv_reference: torch.Tensor, uv_neighbors: torch.Tensor, max_error: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Triangulates reference pixels (N, 2) against their matches (K, N, 2) in normalized coordinates, keeping the best neighbor per
    point; returns the points (N, 3) and the mask of reprojection errors below max_error."""
    xy_reference = (uv_reference + 1.0) * 0.5 * torch.tensor([reference.camera.width, reference.camera.height])
    xy_neighbors = [(uv + 1.0) * 0.5 * torch.tensor([view.camera.width, view.camera.height]) for view, uv in zip(neighbors, uv_neighbors)]
    points = triangulate(
        reference.w2c[:3], torch.stack([view.w2c[:3] for view in neighbors]),
        reference.camera.screen_to_cam(xy_reference)[:, :2], torch.stack([view.camera.screen_to_cam(xy)[:, :2] for view, xy in zip(neighbors, xy_neighbors)]),
    )
    errors = torch.stack([
        torch.maximum(reprojection_errors(reference, view_points, xy_reference), reprojection_errors(view, view_points, xy))
        for view, view_points, xy in zip(neighbors, points, xy_neighbors)
    ])
    errors[(uv_neighbors.abs() > 1.0).any(dim=-1)] = torch.inf
    errors, best_neighbor = errors.min(dim=0)
    return points[best_neighbor, torch.arange(points.shape[1])], errors < max_error


def triangulate_reference_view(
    matcher: torch.nn.Module, reference: View, neighbors: list[View], n_samples: int, max_error: float,
    images: list[torch.Tensor] | None = None, masks: list[torch.Tensor] | None = None, matches: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triangulates samples of dense matches between a reference view and its neighbors; returns points, colors, distances to the
    reference camera, and the sampled reference pixels. Optional images (reference first) replace the views' own, optional masks
    restrict the samples to masked pixels, optional matches (match_views output for these images) skip the matching."""
    images = [view.rgb for view in [reference, *neighbors]] if images is None else images
    warps, overlap = match_views(matcher, images[0], images[1:]) if matches is None else matches
    height, width = warps.shape[1:3]
    overlap = overlap.flatten(1)
    if masks is not None:
        reference_mask = torch.nn.functional.interpolate(masks[0][None, None].float(), size=(height, width), mode='bilinear', align_corners=False)[0, 0] > 0.25
        overlap = torch.where(reference_mask.flatten(), overlap, 0.0)
    overlap = overlap.max(dim=0).values
    if not overlap.any():
        empty = torch.empty((0, 3))
        return empty, empty, empty[:, 0], empty[:, :2]
    # sampling in the reference view
    overlap[overlap > 0.05] = 1.0  # sample confident matches uniformly
    samples = torch.multinomial(overlap, min(n_samples, overlap.shape[0]), replacement=False)
    uv_reference = torch.stack([(2 * (samples % width) + 1) / width, (2 * (samples // width) + 1) / height], dim=-1) - 1.0
    uv_neighbors = warps.flatten(1, 2)[:, samples]
    if masks is not None:
        for uv, mask in zip(uv_neighbors, masks[1:]):  # matches into unmasked neighbor pixels are moved out of the image
            uv[sample_image(mask[None].float(), uv)[0] <= 0.25] = 2.0
    points, valid_mask = triangulate_queries(reference, neighbors, uv_reference, uv_neighbors, max_error)
    points, uv_reference = points[valid_mask], uv_reference[valid_mask]
    colors = sample_image(images[0], uv_reference).T
    distances = (points - reference.position).norm(dim=-1)
    return points, colors, distances, uv_reference


def camera_change_statistics(views: Iterable[View], keyframe_indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the temporal median plate of a static camera (3, H, W), the fraction of frames in which each pixel deviates from it
    (H, W), the deviating pixels at the keyframes (K, H, W), and the 8-bit keyframes on the cpu (K, 3, H, W); a pixel deviates by more
    than five robust noise levels (at least 10/255), tolerating one pixel of jitter."""
    frames = torch.stack([(view.rgb * 255.0).round().to(torch.uint8) for view in views])  # (T, 3, H, W)
    height, width = frames.shape[2:]
    plate, mad = (torch.empty((3, height, width)) for _ in range(2))
    for y in range(0, height, 64):  # row tiles bound the memory of the float copies
        tile = frames[:, :, y:y + 64].float()
        plate[:, y:y + 64] = tile.median(dim=0).values
        mad[:, y:y + 64] = (tile - plate[:, y:y + 64]).abs().median(dim=0).values
    threshold = torch.clamp_min(5.0 * 1.4826 * mad.amax(dim=0).median(), 10.0)
    plate_max = torch.nn.functional.max_pool2d(plate[None], 3, stride=1, padding=1)[0]
    plate_min = -torch.nn.functional.max_pool2d(-plate[None], 3, stride=1, padding=1)[0]

    def changed(frame: torch.Tensor) -> torch.Tensor:
        residual = torch.clamp_min(frame - plate_max, 0.0) + torch.clamp_min(plate_min - frame, 0.0)
        mask = (residual.amax(dim=0) > threshold)[None, None].float()
        return torch.nn.functional.max_pool2d(-torch.nn.functional.max_pool2d(-mask, 3, stride=1, padding=1), 3, stride=1, padding=1)[0, 0] > 0.5

    masks = torch.stack([changed(frame.float()) for frame in frames])
    return plate / 255.0, masks.sum(dim=0) / masks.shape[0], masks[keyframe_indices], frames[keyframe_indices].cpu()


@torch.no_grad()
def compute_dense_point_cloud(
    dataset: BaseDataset,
    n_reference_views: int = 180,
    n_neighbors: int = 3,
    n_samples_per_reference_view: int = 20_000,
    max_reprojection_error: float = 1.0,
    roma_setting: str = 'base',
    load_in_workers: bool = False,
) -> tuple[BasicPointCloud, torch.Tensor]:
    """Returns a dense colored point cloud from the training views and each point's distance to the camera of its reference view (N).
    load_in_workers decodes the images in DataLoader workers (for image data that is not preloaded)."""
    views = list(dataset.train())
    if len(views) < 2:
        raise Framework.DatasetError('dense point clouds require at least two training views')
    for view in views:
        if not isinstance(view.camera, PerspectiveCamera) or view.camera.distortion is not None:
            raise Framework.DatasetError('dense point clouds can only be computed for perspective cameras without distortion')
    reference_indices, neighbor_indices = select_views(views, n_reference_views, n_neighbors)
    pairs = list(zip(reference_indices.tolist(), neighbor_indices.tolist()))
    loader = get_ordered_dataloader([views[i] for r, ns in pairs for i in (r, *ns)], ['rgb']) if load_in_workers else None
    matcher = load_roma(roma_setting)
    with highest_matmul_precision():
        results = []
        for r, ns in Logger.log_progress(pairs, desc='computing dense point cloud'):
            reference, neighbors = (views[r], [views[i] for i in ns]) if loader is None else (next(loader), [next(loader) for _ in ns])
            results.append(triangulate_reference_view(matcher, reference, neighbors, n_samples_per_reference_view, max_reprojection_error))
    del matcher, loader
    torch.cuda.empty_cache()
    positions, colors, distances, _ = (torch.cat(result) for result in zip(*results))
    Logger.log_info(f'triangulated {positions.shape[0]:,} points from {len(reference_indices)} reference views')
    return BasicPointCloud(positions, colors.clamp(0.0, 1.0)), distances


@torch.no_grad()
def compute_dense_4d_point_cloud(
    dataset: BaseDataset,
    static_point_cloud: BasicPointCloud | None = None,
    keyframe_stride: int = 10,
    n_static_samples_per_view: int = 40_000,
    n_dynamic_samples_per_view: int = 1_000,
    n_neighbors: int = 3,
    max_reprojection_error: float = 1.0,
    roma_setting: str = 'base',
    max_change_fraction: float = 0.1,
    max_line_of_sight_ratio: float = 3.0,
    min_line_of_sight_jump: float = 0.02,
    max_isolation: float = 5.0,
    load_in_workers: bool = False,
) -> tuple[TemporalPointCloud, torch.Tensor]:
    """Returns a temporal point cloud of a multi-view video with static cameras and the static points' camera distances: the given point
    cloud (or, without one, the triangulated temporal median plates, excluding pixels that change in more than max_change_fraction of
    the frames) as static points, and the pixels deviating from the plates at every keyframe_stride-th frame, triangulated across the
    cameras and tracked to the next keyframe for their velocity, as keyframes; tracks moving along the line of sight by more than
    max_line_of_sight_ratio times across it and min_line_of_sight_jump times the camera distance get no velocity, and keyframe points
    farther than max_isolation times the median from their three nearest neighbors are dropped. load_in_workers decodes the frames in
    DataLoader workers (for image data that is not preloaded)."""
    cameras: dict[tuple, list[View]] = {}
    for view in dataset.train():  # the cameras do not move, so the position identifies the camera
        cameras.setdefault(tuple(view.position_numpy.round(6).tolist()), []).append(view)
    camera_views = [sorted(views, key=lambda view: view.timestamp) for views in cameras.values()]
    n_frames = len(camera_views[0])
    if len(camera_views) < 2 or any(len(views) != n_frames for views in camera_views):
        raise Framework.DatasetError('dense 4d point clouds require at least two static cameras with one frame per timestamp each')
    keyframe_indices = list(range(keyframe_stride // 2, n_frames, keyframe_stride))  # centered in the frames each keyframe represents
    keyframe_times = [camera_views[0][index].timestamp for index in keyframe_indices]
    plates, static_masks, change_masks, keyframe_frames = [], [], [], []
    loader = get_ordered_dataloader([view for views in camera_views for view in views], ['rgb']) if load_in_workers else None
    for views in Logger.log_progress(camera_views, desc='computing change statistics', leave=False):
        plate, change_fractions, keyframe_masks, frames = camera_change_statistics(views if loader is None else (next(loader) for _ in views), keyframe_indices)
        plates.append(plate)
        static_masks.append(torch.nn.functional.max_pool2d((change_fractions > max_change_fraction)[None, None].float(), 11, stride=1, padding=5)[0, 0] < 0.5)  # 5 px margin to the moving content
        change_masks.append(keyframe_masks)
        keyframe_frames.append(frames)
    del loader  # shuts the workers down
    Logger.log_info(f'moving content covers {sum(mask.sum().item() for mask in change_masks) / sum(mask.numel() for mask in change_masks):.1%} of the keyframe pixels, '
                    f'{1.0 - sum(mask.sum().item() for mask in static_masks) / sum(mask.numel() for mask in static_masks):.1%} of the plates are excluded')
    first_frames = [views[0] for views in camera_views]
    reference_indices, neighbor_indices = select_views(first_frames, len(first_frames), n_neighbors)
    pairs = list(zip(reference_indices.tolist(), neighbor_indices.tolist()))
    matcher = load_roma(roma_setting)
    with highest_matmul_precision():
        # static stage: the given point cloud, otherwise the plates triangulated as one static scene
        if static_point_cloud is not None:
            static_positions, static_colors = static_point_cloud.positions.cuda(), static_point_cloud.colors.cuda()
            static_distances = torch.cdist(static_positions, torch.stack([view.position for view in first_frames])).min(dim=1).values
        else:
            results = [
                triangulate_reference_view(matcher, first_frames[r], [first_frames[i] for i in ns], n_static_samples_per_view, max_reprojection_error,
                                           images=[plates[i] for i in (r, *ns)], masks=[static_masks[i] for i in (r, *ns)])[:3]
                for r, ns in Logger.log_progress(pairs, desc='triangulating the static plates', leave=False)
            ]
            static_positions, static_colors, static_distances = (torch.cat(result) for result in zip(*results))
        Logger.log_info(f'static stage: {static_positions.shape[0]:,} points')
        # dynamic stage: the deviating pixels per keyframe, tracked to the next keyframe for their velocity
        keyframes, n_tracked, matches = [], 0, {}  # (keyframe, reference) -> neighbor matches, shared by triangulation and tracking
        for k, frame_index in enumerate(Logger.log_progress(keyframe_indices, desc='triangulating the moving content', leave=False)):
            next_k = k + 1 if k + 1 < len(keyframe_indices) else k - 1  # the last keyframe tracks backward
            # keyframe images of all cameras, converted as by the image loader
            images, next_images = ([(frames[index].float() / 255).cuda() for frames in keyframe_frames] for index in (k, next_k))
            matches = {key: value for key, value in matches.items() if key[0] >= k - 1}  # the last keyframe tracks into the previous one
            results = []
            for r, ns in pairs:
                reference, neighbors = camera_views[r][frame_index], [camera_views[i][frame_index] for i in ns]
                if (k, r) not in matches:
                    matches[k, r] = match_views(matcher, images[r], [images[i] for i in ns])
                positions, colors, _, uv = triangulate_reference_view(
                    matcher, reference, neighbors, n_dynamic_samples_per_view, max_reprojection_error,
                    images=[images[i] for i in (r, *ns)], masks=[change_masks[i][k] for i in (r, *ns)], matches=matches[k, r])
                velocities = torch.zeros_like(positions)
                if positions.shape[0] > 0 and next_k >= 0:
                    # the points' pixels at the next keyframe, triangulated against that frame's neighbors
                    next_reference, next_neighbors = camera_views[r][keyframe_indices[next_k]], [camera_views[i][keyframe_indices[next_k]] for i in ns]
                    temporal_warps, temporal_overlap = match_views(matcher, images[r], [next_images[r]])
                    uv_next = sample_warps(temporal_warps, uv)[0]
                    if (next_k, r) not in matches:
                        matches[next_k, r] = match_views(matcher, next_images[r], [next_images[i] for i in ns])
                    next_positions, valid = triangulate_queries(next_reference, next_neighbors, uv_next, sample_warps(matches[next_k, r][0], uv_next), max_reprojection_error)
                    confident = sample_image(temporal_overlap, uv)[0] > 0.05
                    still_moving = sample_image(change_masks[r][next_k][None].float(), uv_next)[0] > 0.25
                    # a depth jump between the two triangulations (e.g. onto the background) moves the point along the line of sight
                    offsets, displacements = positions - reference.position, next_positions - positions
                    distances = offsets.norm(dim=-1)
                    along = (displacements * offsets).sum(dim=-1).abs() / distances
                    across = torch.linalg.cross(displacements, offsets).norm(dim=-1) / distances
                    no_depth_jump = (along <= max_line_of_sight_ratio * across) | (along <= min_line_of_sight_jump * distances)
                    tracked = valid & confident & still_moving & no_depth_jump
                    velocities[tracked] = (next_positions[tracked] - positions[tracked]) / (keyframe_times[next_k] - keyframe_times[k])
                results.append((positions, colors, velocities))
            positions, colors, velocities = (torch.cat(result) for result in zip(*results))
            if positions.shape[0] > 3:  # isolated points are mismatches and would get large initial scales
                isolation = knn(positions, 3)[0].mean(dim=1).sqrt()
                keep = isolation <= max_isolation * isolation.median()
                positions, colors, velocities = positions[keep], colors[keep], velocities[keep]
            n_tracked += (velocities != 0.0).any(dim=1).sum().item()
            keyframes.append(KeyframePointCloud(positions, colors.clamp(0.0, 1.0), timestamp=keyframe_times[k], velocities=velocities))
    del matcher
    torch.cuda.empty_cache()
    n_dynamic = sum(keyframe.n_points for keyframe in keyframes)
    Logger.log_info(f'dynamic stage: {n_dynamic:,} points over {len(keyframes)} keyframes, {n_tracked / max(n_dynamic, 1):.1%} with a tracked velocity')
    return TemporalPointCloud(BasicPointCloud(static_positions, static_colors.clamp(0.0, 1.0)), keyframes), static_distances
