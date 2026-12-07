"""
Datasets/SelfCap.py: Provides a dataset class for undistorted windows of SelfCap scenes (e.g., the FreeTimeGS and MoRel evaluation windows).
Data available at https://zju3dv.github.io/longvolcap/.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

import Framework
from Cameras.Perspective import PerspectiveCamera
from Cameras.utils import invert_3d_affine
from Datasets.Base import BaseDataset
from Datasets.utils import compute_scaled_image_size, View, ImageData, BasicPointCloud, TemporalPointCloud, KeyframePointCloud


def opencv_matrix_constructor(loader, node):
    mapping = loader.construct_mapping(node, deep=True)
    return np.array(mapping['data'], dtype=np.float64).reshape((mapping['rows'], mapping['cols']))


yaml.add_constructor('tag:yaml.org,2002:opencv-matrix', opencv_matrix_constructor, Loader=yaml.FullLoader)


def read_opencv_yaml(path: Path) -> dict[str, Any]:
    """Reads an OpenCV yaml file."""
    lines = path.read_text().splitlines()
    if lines and lines[0].startswith('%YAML'):
        lines = lines[1:]
    return yaml.load('\n'.join(lines), Loader=yaml.FullLoader)


@Framework.Configurable.configure(
    PATH='dataset/selfcap_ftgs/corgi1',
    IMAGE_SCALE_FACTOR=None,
    NEAR_PLANE=1.0,
    FAR_PLANE=20.0,
    CALIBRATION_NEAR_FAR=True,  # use the near/far planes from extri.yml instead of NEAR_PLANE/FAR_PLANE
    WINDOW=None,  # 'short', 'medium', or 'long' MoRel window, None = all frames
    MAX_FRAMES=-1,  # -1 = all frames of the window
    FRAME_INDEX=None,  # if set, loads only this frame of the window as a static scene
    TEST_CAMERA=None,  # None = test camera from the metadata
    POINTCLOUD_STEP=1,  # point cloud of every N-th frame as keyframe, 0 = static points only
    FRAME_RATE_FROM_SYNC_OFFSETS=True,  # combined frame rate of the training cameras, whose sync offsets interleave their frames
    EVAL_MODE=True,
)
class CustomDataset(BaseDataset):
    """Dataset class for SelfCap scenes."""

    def load(self) -> tuple[list[PerspectiveCamera], dict[str, list[View]]]:
        """Loads the dataset into a dict containing lists of views for training and testing."""
        try:
            metadata_path = next(path for path in (self.dataset_path / 'ftgs_meta.json', self.dataset_path / 'morel_meta.json') if path.exists())
        except StopIteration:
            raise Framework.DatasetError(f'no ftgs_meta.json or morel_meta.json in {self.dataset_path}')
        metadata: dict[str, Any] = json.loads(metadata_path.read_text())
        extrinsics = read_opencv_yaml(self.dataset_path / 'optimized' / 'extri.yml')
        intrinsics = read_opencv_yaml(self.dataset_path / 'optimized' / 'intri.yml')
        # timestamp = frame time - sync offset (in seconds)
        sync_offsets: dict[str, float] = json.loads((self.dataset_path / 'optimized' / 'sync.json').read_text())
        fps = float(metadata['fps'])

        # frame window [start, end)
        start, end = metadata['windows'][self.WINDOW] if self.WINDOW is not None else (0, min(metadata['frames_per_camera'].values()))
        if self.MAX_FRAMES > 0:
            end = min(end, start + self.MAX_FRAMES)
        if self.FRAME_INDEX is not None:
            start, end = start + self.FRAME_INDEX, start + self.FRAME_INDEX + 1
        absolute_start = metadata['absolute_window'][0] + start

        # create cameras and views
        camera_names = extrinsics['names']
        if self.CALIBRATION_NEAR_FAR:  # identical for all cameras
            self._camera_settings.near_plane = float(extrinsics[f'n_{camera_names[0]}'])
            self._camera_settings.far_plane = float(extrinsics[f'f_{camera_names[0]}'])
        test_camera = self.TEST_CAMERA if self.TEST_CAMERA is not None else metadata['test_camera']
        cameras: list[PerspectiveCamera] = []
        data: dict[str, list[View]] = {subset: [] for subset in self.subsets}
        for camera_index, name in enumerate(camera_names):
            K = intrinsics[f'K_{name}']
            width, height = int(intrinsics[f'W_{name}']), int(intrinsics[f'H_{name}'])
            scaled_width, scaled_height = compute_scaled_image_size((width, height), self.IMAGE_SCALE_FACTOR)
            scale_x, scale_y = scaled_width / width, scaled_height / height
            # K has pixel centers at integer coordinates
            camera = PerspectiveCamera(
                shared_settings=self._camera_settings, width=scaled_width, height=scaled_height,
                focal_x=K[0, 0] * scale_x, focal_y=K[1, 1] * scale_y, center_x=(K[0, 2] + 0.5) * scale_x, center_y=(K[1, 2] + 0.5) * scale_y,
            )
            cameras.append(camera)
            w2c = np.eye(4)
            w2c[:3, :3] = extrinsics[f'Rot_{name}']
            w2c[:3, 3] = extrinsics[f'T_{name}'].flatten()
            c2w = invert_3d_affine(w2c)
            subset = 'test' if name == test_camera else 'train'
            for frame_idx in range(start, end):
                data[subset].append(View(
                    camera=camera,
                    camera_index=camera_index,
                    frame_idx=frame_idx - start,
                    c2w=c2w,
                    timestamp=(frame_idx - start) / fps - sync_offsets[name],
                    rgb=ImageData(self.dataset_path / 'images' / name / f'{frame_idx:06d}.png', n_channels=3, scale_factor=self.IMAGE_SCALE_FACTOR),
                ))
        if not data['test']:
            raise Framework.DatasetError(f'test camera "{test_camera}" not found in {self.dataset_path}')

        views = data['train'] + data['test']
        for global_frame_idx, view in enumerate(views):
            view.global_frame_idx = global_frame_idx

        # setup temporal information and normalize timestamps
        min_timestamp = min(view.timestamp for view in views)
        max_timestamp = max(view.timestamp for view in views)
        self.frames_per_second = fps
        if self.FRAME_RATE_FROM_SYNC_OFFSETS:
            phases = np.sort([-sync_offsets[name] * fps % 1.0 for name in camera_names if name != test_camera or not self.EVAL_MODE])
            self.frames_per_second /= np.diff(phases, append=phases[0] + 1.0).max()
        self.time_range_in_seconds = (0.0, max_timestamp - min_timestamp)
        duration = max_timestamp - min_timestamp
        for view in views:
            view.timestamp = (view.timestamp - min_timestamp) / duration
        if not self.EVAL_MODE:
            data['train'] += data['test']

        # load point clouds: first frame or closest dense point cloud as static points, per-frame point clouds as keyframes
        static_point_cloud_path = self.dataset_path / 'points3d.ply'
        if not static_point_cloud_path.exists():
            center = absolute_start + (end - start - 1) / 2
            static_point_cloud_path = min((self.dataset_path / 'dense_pcds').glob('*.ply'), key=lambda path: (abs(int(path.stem) - center), int(path.stem)))
            Framework.Logger.log_warning(f'no points3d.ply in {self.dataset_path}, using the closest dense point cloud {static_point_cloud_path.name}')
        static_point_cloud = BasicPointCloud.from_ply(static_point_cloud_path)
        if self.FRAME_INDEX is not None:
            point_cloud = BasicPointCloud.from_ply(self.dataset_path / 'pcds' / f'{absolute_start:06d}.ply')
            self.point_cloud = BasicPointCloud(torch.cat([static_point_cloud.positions, point_cloud.positions]), torch.cat([static_point_cloud.colors, point_cloud.colors]))
        elif self.POINTCLOUD_STEP > 0:
            keyframes = []
            for frame_idx in range(start, end, self.POINTCLOUD_STEP):
                point_cloud = BasicPointCloud.from_ply(self.dataset_path / 'pcds' / f'{absolute_start + frame_idx - start:06d}.ply')
                keyframes.append(KeyframePointCloud(point_cloud.positions, point_cloud.colors, timestamp=((frame_idx - start) / fps - min_timestamp) / duration))
            self.point_cloud = TemporalPointCloud(static=static_point_cloud, keyframes=keyframes)
        else:
            self.point_cloud = static_point_cloud
        Framework.Logger.log_info(f'frames [{start}, {end}) of {self.dataset_path.name}, {len(data["train"])} train / {len(data["test"])} test views')
        return cameras, data
