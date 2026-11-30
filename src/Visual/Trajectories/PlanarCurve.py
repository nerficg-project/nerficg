"""
Visual/Trajectories/PlanarCurve.py: Trajectories moving the camera along a closed planar curve around a reference view while
looking at a fixed point in front of it.
Adapted from DyCheck (iPhone dataset) by Gao et al. 2022 (https://github.com/KAIR-BAIR/dycheck/blob/main).
"""

from abc import abstractmethod
from typing import Callable

import numpy as np

from Cameras.utils import look_at
from Datasets.utils import View
from Visual.Trajectories.utils import CameraTrajectory, Cycle, Frozen, TimeSchedule, get_default_lookat, get_target_view


class PlanarCurveTrajectory(CameraTrajectory):
    """Base class for trajectories moving the camera along a closed planar curve around a reference view while looking at
    a fixed point in front of it. Rotations join seamlessly, the start pose is not repeated at the end."""

    def __init__(
        self,
        reference_view_rel_id: float = 0.5,
        custom_lookat: np.ndarray | None = None,
        custom_up: np.ndarray | None = None,
        n_views_per_rotation: int = 90,
        n_rotations: int = 1,
        degree: float = 30,
        time: TimeSchedule = Frozen(),
    ) -> None:
        super().__init__(time)
        self.reference_view_rel_id = reference_view_rel_id
        self.custom_lookat = custom_lookat
        self.custom_up = custom_up
        self.n_views_per_rotation = n_views_per_rotation
        self.n_rotations = n_rotations
        self.degree = degree

    @staticmethod
    @abstractmethod
    def curve(angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns the image plane coordinates of the curve with unit scale for angles in [0, 2 pi), starting at the origin
        or centered at it."""
        pass

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, View]:
        """Returns the poses of the camera path and its target view."""
        target_view = get_target_view(reference_views, self.reference_view_rel_id)
        lookat = get_default_lookat(target_view, reference_views) if self.custom_lookat is None else self.custom_lookat
        up = target_view.up_numpy if self.custom_up is None else self.custom_up
        n_views = self.n_views_per_rotation * self.n_rotations
        angles = 2 * np.pi * np.arange(n_views) / self.n_views_per_rotation
        return get_planar_curve_poses(target_view, lookat, up, angles, self.degree, self.curve), target_view


def get_planar_curve_poses(
    reference_view: View,
    lookat: np.ndarray,
    up: np.ndarray,
    angles: np.ndarray,
    degree: float,
    curve: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Returns (n, 4, 4) poses looking at lookat from positions on a closed curve in the image plane of the reference
    view, one per angle (2 pi per rotation). The curve is scaled to span the given degree as seen from lookat."""
    scale = np.linalg.norm(reference_view.position_numpy - lookat) * np.tan(degree / 360 * np.pi)
    x, y = curve(angles)
    positions_camera = np.stack([scale * x, scale * y, np.zeros_like(angles), np.ones_like(angles)], axis=1)
    positions_world = (reference_view.c2w_numpy @ positions_camera.T).T[:, :3]
    return np.stack([look_at(eye, lookat, up) for eye in positions_world])


class Circle(PlanarCurveTrajectory):
    """A trajectory moving the camera along a circle centered at the reference view, by default freezing time at the reference view."""

    @staticmethod
    def curve(angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.cos(angles), np.sin(angles)


class Lemniscate(PlanarCurveTrajectory):
    """A trajectory moving the camera along a lemniscate starting at the reference view, by default freezing time at the reference view."""

    @staticmethod
    def curve(angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cos_t = np.cos(angles + np.pi / 2)
        sin_t = np.sin(angles + np.pi / 2)
        denom = 1 + sin_t ** 2
        return cos_t / denom, cos_t * sin_t / denom


class NovelView(Lemniscate):
    """DyCheck's novel view trajectory: a single lemniscate while freezing time at the reference view."""


class BulletTime(Lemniscate):
    """DyCheck's bullet time trajectory: repeated lemniscates while time runs from 0 to 1 once."""

    def __init__(
        self,
        reference_view_rel_id: float = 0.5,
        custom_lookat: np.ndarray | None = None,
        custom_up: np.ndarray | None = None,
        n_views_per_rotation: int = 90,
        n_rotations: int = 2,
        degree: float = 10,
        time: TimeSchedule = Cycle(),
    ) -> None:
        super().__init__(reference_view_rel_id, custom_lookat, custom_up, n_views_per_rotation, n_rotations, degree, time)
