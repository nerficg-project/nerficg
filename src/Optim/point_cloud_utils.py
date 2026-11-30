"""
Optim/point_cloud_utils.py: Dense point clouds from images and poses via triangulated RoMa v2 correspondences.
The approach follows the initialization proposed in EDGS (see https://arxiv.org/abs/2504.13204).
"""

import logging
from contextlib import contextmanager

import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, View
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
