"""Visual/Trajectories/utils.py: Base class, time schedules and utilities for camera trajectories."""

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from inspect import isabstract
import re

import numpy as np
from scipy.spatial.distance import pdist

import Framework
from Logging import Logger
from Datasets.Base import BaseDataset
from Datasets.utils import View


class TimeSchedule(ABC):
    """Defines the timestamps of a trajectory's views, independent of its camera path."""

    @abstractmethod
    def __call__(self, target_views: list[View], timeline: list[View]) -> np.ndarray:
        """Returns the timestamps of the generated views, given the target view of each one and the timeline holding
        the timestamps to replay."""
        pass


@dataclass(frozen=True)
class Frozen(TimeSchedule):
    """Freezes time, by default at the timestamp of the first target view."""
    timestamp: float | None = None

    def __call__(self, target_views: list[View], timeline: list[View]) -> np.ndarray:
        return np.full(len(target_views), target_views[0].timestamp if self.timestamp is None else self.timestamp)


@dataclass(frozen=True)
class Replay(TimeSchedule):
    """Replays the sorted timestamps of the timeline, resampled to the number of views. Sorting makes time run forward
    for multi-camera datasets, whose views are ordered by camera."""

    def __call__(self, target_views: list[View], timeline: list[View]) -> np.ndarray:
        timestamps = np.sort([view.timestamp for view in timeline])
        return timestamps[np.round(np.linspace(0, len(timestamps) - 1, len(target_views))).astype(int)]


@dataclass(frozen=True)
class Cycle(TimeSchedule):
    """Runs time from 0 to 1 every n_views_per_cycle views (default: once over the whole trajectory).
    For methods that treat time as the phase of a loop, periodic excludes 1, so consecutive cycles join seamlessly.
    Otherwise, each cycle ends exactly at 1, the last captured timestamp."""
    n_views_per_cycle: int | None = None
    periodic: bool = False

    def __call__(self, target_views: list[View], timeline: list[View]) -> np.ndarray:
        n_views_per_cycle = self.n_views_per_cycle or len(target_views)
        steps = np.arange(len(target_views)) % n_views_per_cycle
        return steps / (n_views_per_cycle if self.periodic else max(n_views_per_cycle - 1, 1))


class CameraTrajectory(ABC):
    """Base class for camera trajectories. A trajectory combines a camera path with a time schedule, which defines the
    timestamps of the generated views. The hyphenated class name (BulletTime -> bullet-time) is the name of the trajectory
    and of its dataset subset."""

    _options: list[str] = []

    def __init__(self, time: TimeSchedule) -> None:
        super().__init__()
        self._trajectory: list[View] = []
        self.name: str = self.option_name()
        self.time = time

    @staticmethod
    def _available() -> list[type['CameraTrajectory']]:
        """Returns all non-abstract subclasses, including presets derived from other trajectories."""
        subclasses = []
        pending = CameraTrajectory.__subclasses__()
        while pending:
            subclass = pending.pop(0)
            pending += subclass.__subclasses__()
            if not isabstract(subclass):
                subclasses.append(subclass)
        return subclasses

    @classmethod
    def option_name(cls) -> str:
        """Returns the name of the camera trajectory."""
        return re.sub(r'(?<!^)(?=[A-Z])', '-', cls.__name__).lower()

    @classmethod
    def list_options(cls) -> list[str]:
        """Lists all available camera trajectories."""
        if not cls._options:
            cls._options = [trajectory.option_name() for trajectory in cls._available()]
        return cls._options

    @classmethod
    def get(cls, trajectory_name: str) -> type['CameraTrajectory']:
        """Returns a camera trajectory class by its name."""
        for trajectory in cls._available():
            if trajectory.option_name() == trajectory_name:
                return trajectory
        raise Framework.VisualizationError(f'Unknown camera trajectory type: {trajectory_name}.\nAvailable options are: {cls.list_options()}')

    @abstractmethod
    def _generate(self, reference_views: list[View]) -> tuple[np.ndarray, View | list[View]]:
        """Returns the (n, 4, 4) poses of the camera path and the target view providing camera and timestamp, either one
        for all poses or one per pose. Trajectories following the reference views return one target view per pose, which
        Replay then replays instead of the reference views."""
        pass

    def generate(self, reference_views: list[View]) -> list[View]:
        """Generates and returns the camera trajectory using a list of reference views."""
        Logger.log_info(f'generating {self.name} trajectory...')
        poses, target_views = self._generate(reference_views)
        if isinstance(target_views, View):
            target_views = [target_views] * len(poses)
            timeline = reference_views
        else:
            timeline = target_views
        # copy each camera once, so trajectory views do not share cameras with the dataset
        cameras = {}
        self._trajectory = []
        for c2w, target_view, timestamp in zip(poses, target_views, self.time(target_views, timeline)):
            if id(target_view.camera) not in cameras:
                cameras[id(target_view.camera)] = deepcopy(target_view.camera)
            self._trajectory.append(View(
                camera=cameras[id(target_view.camera)],
                camera_index=target_view.camera_index,
                frame_idx=target_view.frame_idx,
                global_frame_idx=target_view.global_frame_idx,
                c2w=c2w,
                timestamp=float(timestamp),
                exif=target_view.exif,
            ))
        return self._trajectory

    def add_to_dataset(self, dataset: BaseDataset, reference_set: str | None = 'train') -> BaseDataset:
        """Adds the camera trajectory to a dataset."""
        if self.name in dataset.subsets:
            Logger.log_info(f'{self.name} trajectory already exists in dataset.')
            return dataset
        if not self._trajectory:
            if reference_set is None:
                reference_views = [*dataset.data['train'], *dataset.data['val'], *dataset.data['test']]
            else:
                reference_views = dataset.data[reference_set]
            self.generate(reference_views)
        dataset.subsets.append(self.name)
        dataset.data[self.name] = self._trajectory
        return dataset


def get_target_view(reference_views: list[View], reference_view_rel_id: float) -> View:
    """Returns the reference view at a relative position in [0, 1]."""
    return reference_views[int(min(1.0, max(0.0, reference_view_rel_id)) * (len(reference_views) - 1))]


def get_default_lookat(view: View, reference_views: list[View], distance_factor: float = 1.0) -> np.ndarray:
    """Returns a point in front of a view at the median distance between the unique reference camera positions, scaled by
    distance_factor. This approximates the scene depth without depending on the near and far plane. Falls back to the
    point between the near and far plane if all reference views share a single position (e.g., a static camera)."""
    positions = np.unique(np.stack([reference_view.position_numpy for reference_view in reference_views]), axis=0)
    if len(positions) < 2:
        return get_near_far_lookat(view)
    distance = np.median(pdist(positions))
    return view.position_numpy + distance_factor * distance * view.forward_numpy


def get_near_far_lookat(view: View) -> np.ndarray:
    """Returns the point between the near and far plane in front of a view (the former default lookat).
    Only meaningful for tight near and far planes, a large far plane moves the point far beyond the scene."""
    return view.position_numpy + (view.camera.near_plane + view.camera.far_plane) / 2 * view.forward_numpy
