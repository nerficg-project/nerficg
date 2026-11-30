"""
Visual/Trajectories/SplinePath.py: A smooth spline trajectory through keyframe views.
Adapted from ZipNeRF (https://github.com/jonbarron/camp_zipnerf).
"""

import numpy as np
import scipy

from Datasets.utils import View
from Visual.Trajectories.utils import CameraTrajectory, Replay, TimeSchedule


class SplinePath(CameraTrajectory):
    """A smooth spline trajectory through the reference views as keyframes, by default replaying their timestamps.
    loop_back closes the path by returning to the first keyframe, reverse_back plays the path forward and backward
    (n_views is rounded down to an even number); both loop seamlessly."""

    def __init__(
        self,
        n_views: int = 480,
        loop_back: bool = False,
        reverse_back: bool = False,
        time: TimeSchedule = Replay(),
    ) -> None:
        super().__init__(time)
        self.n_views = n_views
        self.loop_back = loop_back
        self.reverse_back = reverse_back

    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, View]:
        """Returns the poses of the camera path and its target view."""
        target_view = reference_views[0]
        keyframes = np.stack([view.c2w_numpy for view in reference_views])
        if self.reverse_back:
            poses = get_spline_poses(keyframes, self.n_views // 2 + 1, endpoint=True)
            poses = np.concatenate([poses, poses[-2:0:-1]])
        elif self.loop_back:
            poses = get_spline_poses(np.concatenate([keyframes, keyframes[:1]]), self.n_views, endpoint=False)
        else:
            poses = get_spline_poses(keyframes, self.n_views, endpoint=True)
        return poses, target_view


def get_spline_poses(
    keyframes: np.ndarray,
    n_views: int,
    endpoint: bool,
    spline_degree: int = 5,
    smoothness: float = 0.03,
    rot_weight: float = 0.1,
    n_buffer: int = 5,
) -> np.ndarray:
    """Returns poses on a smooth B-spline path through keyframe poses, sampled uniformly in the spline parameter.

    Args:
        keyframes: (n, 4, 4) array of keyframe poses.
        n_views: number of returned poses.
        endpoint: if True, the path ends exactly at the last keyframe.
        spline_degree: polynomial degree of the B-spline.
        smoothness: parameter for spline smoothing, 0 forces exact interpolation.
        rot_weight: relative weighting of rotation/translation in the spline solve.
        n_buffer: number of buffer poses inserted at the start and end of the path, helps keep its ends straight.

    Returns:
        (n_views, 4, 4) array of poses.
    """
    # buffer poses, shifted along the forward axis of the first and last keyframe
    dz = np.mean(np.linalg.norm(np.diff(keyframes[:, :3, 3], axis=0), axis=-1))
    def shift(pose: np.ndarray, distance: float) -> np.ndarray:
        result = pose.copy()
        result[:3, 3] += result[:3, 2] / np.linalg.norm(result[:3, 2]) * distance
        return result
    prefix = [shift(keyframes[0], (i + 1) * dz) for i in reversed(range(n_buffer))]
    suffix = [shift(keyframes[-1], -(i + 1) * dz) for i in range(n_buffer)]
    poses = np.stack([*prefix, *keyframes, *suffix])

    # the spline interpolates each pose as three points: position, a point behind and a point below the camera
    positions = poses[:, :3, 3]
    points = np.stack([positions, positions - rot_weight * poses[:, :3, 2], positions + rot_weight * poses[:, :3, 1]], axis=1)
    points = points.reshape(len(poses), -1)

    # identical adjacent keyframes give a zero-length chord, which splprep rejects:
    # fit the unique poses only and let duplicates share one spline parameter, so the camera holds there
    is_new = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9])
    n_unique = int(is_new.sum())
    if n_unique < 2:
        return np.repeat(keyframes[:1], n_views, axis=0)
    tck, u_unique = scipy.interpolate.splprep(points[is_new].T, k=min(spline_degree, n_unique - 1), s=smoothness)
    u_keyframes = u_unique[np.cumsum(is_new) - 1]
    # sample uniformly in the spline parameter, or in the keyframe index if duplicates hold the camera
    u_sampling = u_keyframes if is_new.all() else np.linspace(0, 1, len(poses))
    u = np.linspace(u_sampling[n_buffer], u_sampling[-1 - n_buffer], n_views, endpoint=endpoint)
    new_points = np.array(scipy.interpolate.splev(np.interp(u, u_sampling, u_keyframes), tck)).T.reshape(n_views, 3, 3)

    # convert back to poses, keeping the interpolated forward axis exact
    positions = new_points[:, 0]
    forward = positions - new_points[:, 1]
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    right = np.cross(new_points[:, 2] - positions, forward)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    down = np.cross(forward, right)
    result = np.tile(np.eye(4), (n_views, 1, 1))
    result[:, :3, :] = np.stack([right, down, forward, positions], axis=-1)
    return result
