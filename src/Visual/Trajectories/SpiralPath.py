"""
Visual/Trajectories/SpiralPath.py: A spiral trajectory for forward-facing scenes.
Used by the original NeRF for LLFF visualizations.
"""

import numpy as np

from Cameras.Base import BaseCamera
from Cameras.utils import look_at
from Datasets.utils import View, get_average_pose
from Visual.Trajectories.utils import CameraTrajectory, Frozen, TimeSchedule


class SpiralPath(CameraTrajectory):
    """A spiral trajectory for forward-facing scenes, by default freezing time at the first reference view."""

    def __init__(self, n_views: int = 120, n_rotations: int = 2, time: TimeSchedule = Frozen()) -> None:
        super().__init__(time)
        self.n_views = n_views
        self.n_rotations = n_rotations

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, View]:
        """Returns the poses of the camera path and its target view."""
        target_view = reference_views[0]
        poses = get_spiral_poses(
            poses=np.stack([view.c2w_numpy for view in reference_views]),
            camera=target_view.camera,
            n_views=self.n_views,
            n_rotations=self.n_rotations
        )
        return poses, target_view


def get_spiral_poses(poses: np.ndarray, camera: BaseCamera, n_views: int, n_rotations: int) -> np.ndarray:
    """Returns (n_views, 4, 4) poses on a spiral path around the average pose, adapted from the original NeRF implementation."""
    average_pose = get_average_pose(poses)
    down = poses[:, :3, 1].sum(axis=0)
    close_depth = camera.near_plane * 0.9
    inf_depth = camera.far_plane * 1.0
    dt = 0.75
    focal = 1.0 / ((1.0 - dt) / close_depth + dt / inf_depth)
    rads = 0.01 * np.quantile(np.abs(poses[:, :3, 3]), q=0.9, axis=0)
    rads = np.concatenate([rads, [1.0]])
    thetas = np.linspace(0.0, 2.0 * np.pi * n_rotations, n_views, endpoint=False)
    c2w = average_pose[:3, :4]
    spiral_poses = []
    for theta in thetas:
        spiral_offset = np.array([np.cos(theta), np.sin(theta), np.sin(theta * 0.5), 1.0]) * rads
        lookat = c2w @ spiral_offset
        eye = c2w @ np.array([0.0, 0.0, -focal, 1.0])
        pose = look_at(eye, lookat, -down)
        spiral_poses.append(pose)
    return np.stack(spiral_poses)
