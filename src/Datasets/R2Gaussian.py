"""
Datasets/R2Gaussian.py: Provides a dataset class for CT data in the format used by r2_gaussian.
"""

from pathlib import Path
import json

import numpy as np
import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, View, ImageData


def angle2pose(detector_source_offset: float, angle: float) -> np.ndarray:
    """
    Transfer angle to pose (c2w) based on scanner geometry.
    1. rotate -90 degree around x-axis (fixed axis),
    2. rotate 90 degree around z-axis  (fixed axis),
    3. rotate angle degree around z axis  (fixed axis).
    """

    phi1 = -np.pi / 2
    R1 = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(phi1), -np.sin(phi1)],
        [0.0, np.sin(phi1), np.cos(phi1)]
    ])
    phi2 = np.pi / 2
    R2 = np.array([
        [np.cos(phi2), -np.sin(phi2), 0.0],
        [np.sin(phi2), np.cos(phi2), 0.0],
        [0.0, 0.0, 1.0],
    ])
    R3 = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rot = np.dot(np.dot(R3, R2), R1)
    trans = np.array([detector_source_offset * np.cos(angle), detector_source_offset * np.sin(angle), 0])
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = trans

    return transform


def load_optical_depth(path: Path) -> torch.Tensor:
    """Loads optical depth from an image file optical depth image from the R2Gaussian dataset."""
    try:
        optical_depth = torch.as_tensor(np.load(path), dtype=torch.float32, device='cpu')[None]
    except Exception:
        raise Framework.DatasetError(f'Failed to load image file: "{path}"')
    return optical_depth


@Framework.Configurable.configure(
    PATH='dataset/ct/r2gaussian/synthetic_dataset/cone_ntrain_25_angle_360/0_chest_cone',
    LOAD_POINT_CLOUD=False,
    NEAR_PLANE=0.01,
    FAR_PLANE=20.0,
)
class CustomDataset(BaseDataset):
    """Dataset class for R2Gaussian CT scenes."""

    def load(self) -> tuple[list[PerspectiveCamera], dict[str, list[View]]]:
        """Loads the dataset into a dict containing lists of views for training and testing."""

        assert self.IMAGE_SCALE_FACTOR is None, 'Image scale factor not supported for this dataset'

        # Read meta data
        meta_data_path = self.dataset_path / 'meta_data.json'
        with open(meta_data_path, "r") as handle:
            meta_data = json.load(handle)
        meta_data["vol"] = self.dataset_path / meta_data["vol"]

        if not "dVoxel" in meta_data["scanner"]:
            meta_data["scanner"]["dVoxel"] = list(np.array(meta_data["scanner"]["sVoxel"]) / np.array(meta_data["scanner"]["nVoxel"]))
        if not "dDetector" in meta_data["scanner"]:
            meta_data["scanner"]["dDetector"] = list(np.array(meta_data["scanner"]["sDetector"]) / np.array(meta_data["scanner"]["nDetector"]))

        # FIXME: from original paper, should be opt-outable
        # ! We will scale the scene so that the volume of interest is in [-1, 1]^3 cube.
        scene_scale = 2 / max(meta_data["scanner"]["sVoxel"])
        for key_to_scale in [
            "dVoxel",
            "sVoxel",
            "sDetector",
            "dDetector",
            "offOrigin",
            "offDetector",
            "DSD",
            "DSO",
        ]:
            meta_data["scanner"][key_to_scale] = (np.array(meta_data["scanner"][key_to_scale]) * scene_scale).tolist()

        # load camera intrinsics
        cam_cfg = meta_data["scanner"]
        if cam_cfg["mode"] != "cone":
            raise Framework.DatasetError(f'unsupported scanner mode: {cam_cfg["mode"]} (only cone-beam scans are supported)')
        if any(cam_cfg["offDetector"]):
            # r2_gaussian's renderer ignores detector offsets as well
            raise Framework.DatasetError('detector offsets (offDetector) are not supported')
        height, width = cam_cfg["nDetector"]  # size of detector in pixels
        height_world, width_world = cam_cfg["sDetector"]  # size of detector in world units (e.g. mm)
        focal_length_world = cam_cfg["DSD"]  # distance from source to detector in world units (e.g. mm)
        focal_x, focal_y = focal_length_world * width / width_world, focal_length_world * height / height_world

        # setup camera
        camera = PerspectiveCamera(
            shared_settings=self._camera_settings, width=width, height=height, focal_x=focal_x, focal_y=focal_y,
        )

        # setup world coordinate system transformation
        world_transform = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])  # CT to Colmap

        # the volume of interest is centered at offOrigin
        volume_center = world_transform[:3, :3] @ np.array(cam_cfg["offOrigin"])
        volume_half_size = np.abs(world_transform[:3, :3]) @ (0.5 * np.array(cam_cfg["sVoxel"]))
        self.bounding_box = torch.tensor(np.stack([volume_center - volume_half_size, volume_center + volume_half_size]), dtype=torch.float32, device='cpu')

        # create view objects
        data: dict[str, list[View]] = {subset: [] for subset in self.subsets}
        global_frame_idx = 0
        for subset in ['train', 'test']:
            split_info = meta_data["proj_" + subset]
            for frame_idx, frame_info in enumerate(split_info):
                frame_angle = frame_info["angle"]
                c2w = world_transform @ angle2pose(cam_cfg["DSO"], frame_angle)
                data[subset].append(View(
                    camera=camera,
                    camera_index=0,
                    frame_idx=frame_idx,
                    global_frame_idx=global_frame_idx,
                    c2w=c2w,
                    alpha=ImageData(self.dataset_path / frame_info["file_path"], n_channels=1, data_scale=scene_scale, load_fn=load_optical_depth),
                ))
                global_frame_idx += 1

        # vol_gt = torch.from_numpy(np.load(meta_data["vol"])).float().cuda()

        if self.LOAD_POINT_CLOUD:
            init_path = self.dataset_path / f'init_{self.dataset_path.name}.npy'
            point_cloud = np.load(init_path)
            positions = point_cloud[:, :3]
            positions = positions @ world_transform[:3, :3].T
            density = point_cloud[:, 3:4]
            self.point_cloud = BasicPointCloud(
                positions=torch.from_numpy(positions).float().cpu(),
                colors=torch.from_numpy(density).repeat(1, 3).float().cpu(),
            )

        return [camera], data
