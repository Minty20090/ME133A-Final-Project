from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Literal, Concatenate

from me133a_final_project.trajectories.trajectory import Trajectory
from me133a_final_project.types import Real, Vec3, Vec, AnyArray
from utils.TrajectoryUtils import goto


class SplineTrajectory[PT: AnyArray, VDim: int, **P](Trajectory[PT, VDim]):
    def __init__(self, t0: Real, duration: Real,
                 spline: Callable[Concatenate[Real, Real, P], tuple[PT, VDim]],
                 *args: P.args, **kwargs: P.kwargs):
        self.spline = spline
        self.args = args
        self.kwargs = kwargs
        self._duration = duration
        super().__init__(t0)

    def compute(self, t: Real) -> tuple[PT, Vec[VDim]]:
        return self.spline(t - self.t0, self.duration, *self.args, **self.kwargs)

    @property
    def duration(self) -> Real:
        return self._duration
