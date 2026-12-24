"""
Datasets/NeAT.py: Provides a dataset class for NeAT data in ADOP format.
"""

import math
from functools import partial
from configparser import ConfigParser

import numpy as np
import torch
from torchvision import io

import Framework
from Cameras.Perspective import PerspectiveCamera
from Cameras.utils import quaternion_to_rotation_matrix
from Datasets.Base import BaseDataset
from Datasets.utils import View, ImageData, compute_scaled_image_size, load_image_simple, read_image_size


def load_ct_data(filename: str, log_space_input: bool, xray_min: float, xray_max: float, projection_factor: float) -> torch.Tensor:
    """Loads an image in NeAT format."""
    try:
        raw_data: torch.Tensor = io.decode_image(input=filename, mode=io.ImageReadMode.UNCHANGED)
    except Exception:
        raise Framework.DatasetError(f'Failed to load image file: "{filename}"')
    if log_space_input:
        return raw_data / xray_max
    # NeAT's log10/log switch has no effect, as the base cancels in the normalization
    return torch.log(raw_data / xray_max) * (projection_factor / math.log(xray_min / xray_max))


def resize_ct_data(optical_depth: torch.Tensor, scale_factor: float) -> torch.Tensor:
    """Downsamples optical depths, which, unlike colors, are not limited to [0, 1]."""
    return torch.nn.functional.interpolate(optical_depth[None], size=compute_scaled_image_size(optical_depth.shape[1:], scale_factor), mode='area')[0]


@Framework.Configurable.configure(
    PATH='dataset/ct/neat/pepper',
    BOUNDS=1.0,  # NeAT reconstructs the volume in [-1, 1]^3
    SPLIT='uniform_25',  # uniform_<n_train> or limited_<degrees>, the sparse-view and limited-angle splits of NeAT
    NEAR_PLANE=0.01,
    FAR_PLANE=20.0,
)
class CustomDataset(BaseDataset):
    """Dataset class for NeAT scenes in ADOP format."""

    def load(self) -> tuple[list[PerspectiveCamera], dict[str, list[View]]]:
        """Loads the dataset into a dict containing lists of views for training and testing."""

        # set bb
        self.bounding_box = torch.tensor([[-self.BOUNDS, -self.BOUNDS, -self.BOUNDS], [self.BOUNDS, self.BOUNDS, self.BOUNDS]], dtype=torch.float32, device='cpu')

        config = ConfigParser()
        # load metadata
        config.read(self.dataset_path / 'dataset.ini')
        projection_factor = config.getfloat('DatasetParams', 'projection_factor')
        scene_scale = config.getfloat('DatasetParams', 'scene_scale')
        xray_min = config.getint('DatasetParams', 'xray_min')
        xray_max = config.getint('DatasetParams', 'xray_max')
        log_space_input = config.getboolean('DatasetParams', 'log_space_input')

        # load camera intrinsics
        config.read(self.dataset_path / 'camera.ini')
        width = config.getint('CameraBase', 'w')
        height = config.getint('CameraBase', 'h')
        focal_x, focal_y, center_x, center_y, s = [float(value) for value in config.get('CameraBase', 'K').split(' ')]

        # load image and mask names
        with open(self.dataset_path / 'images.txt', 'r') as file:
            image_names = file.readlines()
        with open(self.dataset_path / 'masks.txt', 'r') as file:
            mask_names = file.readlines()

        # this is a specialized loader, so let's make sure all assumptions are met
        with open(self.dataset_path / 'camera_indices.txt', 'r') as file:
            if any(int(line) != 0 for line in file):
                raise Framework.DatasetError('The NeAT loader only supports scenes with a single camera.')
        if s != 0:
            raise Framework.DatasetError('The NeAT loader does not support cameras with non-zero skew.')
        if read_image_size(self.dataset_path / 'images' / image_names[0].strip()) != (width, height):
            raise Framework.DatasetError('The NeAT loader requires all images to have the resolution specified in camera.ini.')

        # NeAT casts the ray of pixel x through x, while pixel centers are at x + 0.5 here
        center_x += 0.5
        center_y += 0.5
        if self.IMAGE_SCALE_FACTOR is not None:
            scaled_width, scaled_height = compute_scaled_image_size((width, height), self.IMAGE_SCALE_FACTOR)
            scale_factor_intrinsics_x = scaled_width / width
            scale_factor_intrinsics_y = scaled_height / height
            focal_x *= scale_factor_intrinsics_x
            focal_y *= scale_factor_intrinsics_y
            center_x *= scale_factor_intrinsics_x
            center_y *= scale_factor_intrinsics_y
            width, height = scaled_width, scaled_height

        # setup camera
        camera = PerspectiveCamera(
            shared_settings=self._camera_settings, width=width, height=height,
            focal_x=focal_x, focal_y=focal_y, center_x=center_x, center_y=center_y,
        )

        # load pose infos
        with open(self.dataset_path / 'poses.txt', 'r') as file:
            pose_infos = file.readlines()

        # setup world coordinate system transformation
        world_transform = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])  # CT to Colmap

        # create views
        data: list[View] = []
        for idx, (image_name, mask_name, pose_info) in enumerate(zip(image_names, mask_names, pose_infos)):
            # extract c2w matrix
            qx, qy, qz, qw, tx, ty, tz = [float(value) for value in pose_info.strip().split(' ')]
            c2w = np.eye(4)
            c2w[:3, :3] = quaternion_to_rotation_matrix(np.array([qw, qx, qy, qz]))
            c2w[:3, 3] = np.array([tx, ty, tz]) * scene_scale
            c2w = world_transform @ c2w
            # setup image data
            optical_depth = ImageData(
                path=self.dataset_path / 'images' / image_name.strip(), n_channels=1, scale_factor=self.IMAGE_SCALE_FACTOR,
                load_fn=partial(load_ct_data, log_space_input=log_space_input, xray_min=xray_min, xray_max=xray_max, projection_factor=projection_factor),
                resize_fn=resize_ct_data,
            )
            # invalid pixels (e.g., saturated detector regions) are masked out
            mask = ImageData(
                path=self.dataset_path / 'masks' / mask_name.strip(), n_channels=1, scale_factor=self.IMAGE_SCALE_FACTOR, load_fn=load_image_simple,
            )
            data.append(View(
                camera=camera,
                camera_index=0,
                frame_idx=idx,
                global_frame_idx=idx,
                c2w=c2w,
                alpha=optical_depth,
                segmentation=mask,
            ))

        # create splits as in NeAT (see https://github.com/darglein/NeAT/blob/main/configs/create_experiments.py)
        split_type, split_value = self.SPLIT.split('_')
        if split_type == 'uniform':
            # sparse-view: test views halfway between the training views
            n_train = int(split_value)
            step = len(data) / n_train
            train_indices = [round(i * step) for i in range(n_train)]
            test_indices = [round((i + 0.5) * step) for i in range(n_train)]
        else:
            # limited-angle: out of at most 361 views, training views inside the range, test views out of 60 outside of it
            n_views = min(361, len(data))
            step = len(data) / n_views
            views = [round(i * step) for i in range(n_views)]
            angles = [i / (len(data) - 1) * 2.0 * math.pi for i in range(len(data))]  # last frame at 360 degrees
            max_angle = math.radians(float(split_value)) + 1e-6
            train_indices = [i for i in views if angles[i] <= max_angle]
            step = n_views / 60
            test_indices = [views[round((i + 0.5) * step)] for i in range(60)]
            test_indices = [i for i in test_indices if angles[i] > max_angle]
        dataset: dict[str, list[View]] = {subset: [] for subset in self.subsets}
        dataset['train'] = [data[i] for i in train_indices]
        dataset['test'] = [data[i] for i in test_indices]

        return [camera], dataset
