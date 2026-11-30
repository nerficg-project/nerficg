"""
Visual/Trajectories/FixedView.py: A trajectory observing the scene from a single, fixed view.
Adapted from DyCheck (iPhone dataset) by Gao et al. 2022 (https://github.com/KAIR-BAIR/dycheck/blob/main).
"""

import numpy as np

from Datasets.utils import View
from Visual.Trajectories.utils import CameraTrajectory, Replay, TimeSchedule, get_target_view


class FixedView(CameraTrajectory):
    """A trajectory observing the scene from a single, fixed view, by default replaying the timestamps of the reference views."""

    def __init__(
        self,
        reference_view_rel_id: float = 0.5,
        n_views: int | None = None,
        time: TimeSchedule = Replay(),
    ) -> None:
        super().__init__(time)
        self.reference_view_rel_id = reference_view_rel_id
        self.n_views = n_views

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, View]:
        """Returns the poses of the camera path and its target view."""
        target_view = get_target_view(reference_views, self.reference_view_rel_id)
        return np.repeat(target_view.c2w_numpy[None], self.n_views or len(reference_views), axis=0), target_view
