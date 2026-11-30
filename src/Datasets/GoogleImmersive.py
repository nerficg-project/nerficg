"""
Datasets/GoogleImmersive.py: Provides a dataset class for undistorted Google Immersive Light Field Video scenes.
Data available at https://github.com/augmentedperception/deepview_video_dataset (last accessed 2026-11-11).
The fisheye videos are undistorted into pinhole frames that keep the principal point and use the smallest focal length (widest
field of view) without invalid borders.
"""

import json
from typing import Any

import numpy as np

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import compute_scaled_image_size, View, ImageData, BasicPointCloud


@Framework.Configurable.configure(
    PATH='dataset/google_immersive/02_Flames',
    IMAGE_SCALE_FACTOR=None,
    NEAR_PLANE=0.1,
    FAR_PLANE=100.0,
    START_FRAME=0,
    NUM_FRAMES=50,  # -1 = all frames from START_FRAME
    TEST_CAMERA=None,  # None = test camera from the metadata
    EVAL_MODE=True,
)
class CustomDataset(BaseDataset):
    """Dataset class for Google Immersive scenes."""

    def load(self) -> tuple[list[PerspectiveCamera], dict[str, list[View]]]:
        """Loads the dataset into a dict containing lists of views for training and testing."""
        try:
            metadata: dict[str, Any] = json.loads((self.dataset_path / 'cameras.json').read_text())
        except IOError:
            raise Framework.DatasetError(f'no cameras.json in {self.dataset_path}')
        fps = float(metadata['fps'])
        start = self.START_FRAME
        end = metadata['num_frames'] if self.NUM_FRAMES < 0 else start + self.NUM_FRAMES
        if end > metadata['num_frames']:
            raise Framework.DatasetError(f'frames [{start}, {end}) exceed the {metadata["num_frames"]} frames of {self.dataset_path.name}')
        test_camera = self.TEST_CAMERA if self.TEST_CAMERA is not None else metadata['test_camera']

        # create cameras and views
        cameras: list[PerspectiveCamera] = []
        data: dict[str, list[View]] = {subset: [] for subset in self.subsets}
        for camera_index, (name, intrinsics) in enumerate(sorted(metadata['cameras'].items())):
            width, height = compute_scaled_image_size((intrinsics['width'], intrinsics['height']), self.IMAGE_SCALE_FACTOR)
            scale_x, scale_y = width / intrinsics['width'], height / intrinsics['height']
            camera = PerspectiveCamera(
                shared_settings=self._camera_settings, width=width, height=height,
                focal_x=intrinsics['focal_x'] * scale_x, focal_y=intrinsics['focal_y'] * scale_y,
                center_x=intrinsics['center_x'] * scale_x, center_y=intrinsics['center_y'] * scale_y,
            )
            cameras.append(camera)
            c2w = np.array(intrinsics['c2w'])
            subset = 'test' if name == test_camera else 'train'
            for frame_idx in range(start, end):
                data[subset].append(View(
                    camera=camera,
                    camera_index=camera_index,
                    frame_idx=frame_idx - start,
                    c2w=c2w,
                    timestamp=(frame_idx - start) / fps,
                    rgb=ImageData(self.dataset_path / 'images' / name / f'{frame_idx:06d}.png', n_channels=3, scale_factor=self.IMAGE_SCALE_FACTOR),
                ))
        if not data['test']:
            raise Framework.DatasetError(f'test camera "{test_camera}" not found in {self.dataset_path}')

        views = data['train'] + data['test']
        for global_frame_idx, view in enumerate(views):
            view.global_frame_idx = global_frame_idx

        # setup temporal information and normalize timestamps
        duration = (end - start - 1) / fps
        self.frames_per_second = fps
        self.time_range_in_seconds = (0.0, duration)
        for view in views:
            view.timestamp /= duration
        if not self.EVAL_MODE:
            data['train'] += data['test']

        # static points triangulated on the first frame of the video
        self.point_cloud = BasicPointCloud.from_ply(self.dataset_path / 'points3d.ply')
        Framework.Logger.log_info(f'frames [{start}, {end}) of {self.dataset_path.name}, {len(data["train"])} train / {len(data["test"])} test views')
        return cameras, data
