"""Visual/Trajectories/FancyZoom.py: A trajectory following the reference views, interrupted by zooms and lemniscates."""

from copy import deepcopy

import numpy as np

from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from Visual.Trajectories.PlanarCurve import Lemniscate, get_planar_curve_poses
from Visual.Trajectories.utils import CameraTrajectory, Replay, TimeSchedule, get_default_lookat


class FancyZoom(CameraTrajectory):
    """A trajectory following the reference views, interrupted by zooms and lemniscates, by default replaying the
    timestamps of the reference views and freezing time during the interruptions."""

    def __init__(
        self,
        n_breaks: int = 2,
        n_zoom_views: int = 90,
        zoom_factor: float = 0.2,
        n_lemniscate_views: int = 60,
        lemniscate_degree: float = 3,
        time: TimeSchedule = Replay(),
    ) -> None:
        super().__init__(time)
        self.n_breaks = n_breaks
        self.n_zoom_views = n_zoom_views
        self.zoom_factor = zoom_factor
        self.n_lemniscate_views = n_lemniscate_views
        self.lemniscate_degree = lemniscate_degree

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, list[View]]:
        """Returns the poses of the camera path and the target view of each pose."""
        break_indices = np.rint(np.linspace(0, len(reference_views) - 1, self.n_breaks + 2)).astype(np.intp)[1:-1]
        poses = []
        target_views = []
        start = 0
        for break_view_idx in break_indices:
            poses += [view.c2w_numpy for view in reference_views[start:break_view_idx]]
            target_views += reference_views[start:break_view_idx]
            break_view = reference_views[break_view_idx]
            # zoom in and out
            for zoom_view_idx in range(self.n_zoom_views):
                focal_scale = 1 + self.zoom_factor * np.sin(zoom_view_idx / self.n_zoom_views * 2 * np.pi)
                zoomed_view = break_view.to_simple()
                zoomed_view.camera = PerspectiveCamera(
                    shared_settings=break_view.camera.shared_settings,
                    width=break_view.camera.width, height=break_view.camera.height,
                    focal_x=break_view.camera.focal_x * focal_scale, focal_y=break_view.camera.focal_y * focal_scale,
                    center_x=break_view.camera.center_x, center_y=break_view.camera.center_y,
                    distortion=deepcopy(break_view.camera.distortion),
                )
                poses.append(break_view.c2w_numpy)
                target_views.append(zoomed_view)
            # lemniscate, returning to the break view
            angles = 2 * np.pi * np.arange(self.n_lemniscate_views) / self.n_lemniscate_views
            lookat = get_default_lookat(break_view, reference_views)
            poses += list(get_planar_curve_poses(break_view, lookat, break_view.up_numpy, angles, self.lemniscate_degree, Lemniscate.curve))
            target_views += [break_view] * len(angles)
            start = break_view_idx
        poses += [view.c2w_numpy for view in reference_views[start:]]
        target_views += reference_views[start:]
        return np.stack(poses), target_views
