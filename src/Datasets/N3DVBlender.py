"""
Datasets/N3DVBlender.py: Provides a dataset class for Neural 3D Video scenes in D-NeRF/Blender format.
See https://github.com/fudan-zvg/4d-gaussian-splatting/tree/main?tab=readme-ov-file#data-preparation (last accessed 2026-02-03).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import ImageData, View, compute_scaled_image_size, read_image_size, BasicPointCloud


@Framework.Configurable.configure(
    PATH='dataset/n3dv/coffee_martini',
    IMAGE_SCALE_FACTOR=0.5,
    NEAR_PLANE=0.2,
    FAR_PLANE=500.0,  # 500 for coffee_martini/flame_salmon_1, 20 for other N3DV scenes
    MAX_TIMESTAMP=10.0,
    EVAL_MODE=True,
)
class CustomDataset(BaseDataset):
    """Dataset class for Neural 3D Video scenes in D-NeRF/Blender format."""

    def load(self) -> tuple[list[PerspectiveCamera], dict[str, list[View]]]:
        """Loads the dataset into a dict containing lists of views for training and testing."""
        camera = None
        # define coordinate system transformations
        cam_transform = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL to Colmap
        world_transform = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])  # Blender to Colmap
        data: dict[str, list[View]] = {subset: [] for subset in self.subsets}
        image_directory_name = 'images'
        image_scale_factor = self.IMAGE_SCALE_FACTOR
        # use pre-downscaled images if possible
        match self.IMAGE_SCALE_FACTOR:
            case 0.5:
                if (self.dataset_path / 'images_2').exists():
                    image_directory_name += '_2'
                    image_scale_factor = None
                else:
                    Framework.Logger.log_warning(f'no "images_2" directory in {self.dataset_path} with pre-downscaled images available')
            case _:
                pass
        global_frame_idx = 0
        for subset in ['train', 'test']:
            metadata_filepath: Path = self.dataset_path / f'transforms_{subset}.json'
            try:
                with open(metadata_filepath, 'r') as f:
                    metadata_file: dict[str, Any] = json.load(f)
            except IOError:
                raise Framework.DatasetError(f'Invalid dataset metadata file path "{metadata_filepath}"')

            # create View objects for this subset
            for frame_idx, frame in Framework.Logger.log_progress(enumerate(metadata_file['frames']), desc=subset, leave=False, total=len(metadata_file['frames'])):
                if frame['time'] >= self.MAX_TIMESTAMP:
                    continue
                rgb_path = self.dataset_path / image_directory_name / f'{Path(frame["file_path"]).name}.png'
                camera_index = int(rgb_path.stem.split("_")[0].replace("cam", ""))
                if self.dataset_path.stem == 'coffee_martini' and camera_index == 13:
                    # see https://github.com/facebookresearch/Neural_3D_Video/issues/5
                    continue

                # setup camera
                if camera is None:
                    width, height = compute_scaled_image_size(read_image_size(rgb_path), image_scale_factor)
                    scale_factor_intrinsic_x = width / int(metadata_file['w'])
                    scale_factor_intrinsic_y = height / int(metadata_file['h'])
                    focal_x = float(metadata_file['fl_x']) * scale_factor_intrinsic_x
                    focal_y = float(metadata_file['fl_y']) * scale_factor_intrinsic_y
                    center_x = float(metadata_file['cx']) * scale_factor_intrinsic_x
                    center_y = float(metadata_file['cy']) * scale_factor_intrinsic_y
                    camera = PerspectiveCamera(
                        shared_settings=self._camera_settings, width=width, height=height,
                        focal_x=focal_x, focal_y=focal_y, center_x=center_x, center_y=center_y,
                    )

                # load camera extrinsics
                c2w = world_transform @ frame['transform_matrix'] @ cam_transform.T
                # setup image data
                rgb = ImageData(rgb_path, n_channels=3, scale_factor=image_scale_factor)
                # insert loaded values
                data[subset].append(View(
                    camera=camera,
                    camera_index=camera_index,
                    frame_idx=frame_idx,
                    global_frame_idx=global_frame_idx,
                    c2w=c2w,
                    timestamp=frame['time'],
                    rgb=rgb,
                ))
                global_frame_idx += 1

        # setup temporal information and normalize timestamps
        min_timestamp = min(view.timestamp for view in data['train'] + data['test'])
        max_timestamp = max(view.timestamp for view in data['train'] + data['test'])
        self.frames_per_second = 30.0
        self.time_range_in_seconds = (min_timestamp, max_timestamp)
        duration = max_timestamp - min_timestamp
        for view in data['train'] + data['test']:
            view.timestamp = (view.timestamp - min_timestamp) / duration
        if not self.EVAL_MODE:
            data['train'] += data['test']

        # load point cloud
        self.point_cloud = BasicPointCloud.from_ply(self.dataset_path / 'points3d.ply')
        self.point_cloud.transform(world_transform)

        return [camera], data
