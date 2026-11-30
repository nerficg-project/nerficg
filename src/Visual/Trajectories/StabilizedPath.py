"""Visual/Trajectories/StabilizedPath.py: A trajectory following the reference views, stabilized by a sliding window average of their poses."""

import numpy as np

import Framework
from Datasets.utils import View, get_average_pose
from Visual.Trajectories.utils import CameraTrajectory, Replay, TimeSchedule


class StabilizedPath(CameraTrajectory):
    """A trajectory following the reference views, stabilized by a sliding window average of their poses, by default replaying their timestamps."""

    def __init__(self, window: int = 5, time: TimeSchedule = Replay()) -> None:
        super().__init__(time)
        if window % 2 == 0 or window < 3:
            raise Framework.VisualizationError('Window size must be an odd number >= 3.')
        self.half_window = window // 2

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, list[View]]:
        """Returns the smoothed poses with the reference views as their target views."""
        reference_poses = np.stack([view.c2w_numpy for view in reference_views])
        n_views = len(reference_poses)
        poses = np.stack([
            get_average_pose(reference_poses[max(0, view_idx - self.half_window):min(n_views, view_idx + self.half_window + 1)])
            for view_idx in range(n_views)
        ])
        return poses, reference_views
