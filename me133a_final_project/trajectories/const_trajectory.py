from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Literal, Concatenate

import numpy as np

from me133a_final_project.trajectories.trajectory import Trajectory
from me133a_final_project.types import Real, Vec, AnyArray
from utils.TrajectoryUtils import goto


class ConstTrajectory[PT: AnyArray, VDim: int](Trajectory[PT, VDim]):
    def __init__(self, t0: Real, duration: Real, p: PT, v_dim: Literal[VDim]):
        self._duration = duration
        self.p = p
        self.v_dim = v_dim
        super().__init__(t0)

    def compute(self, t: Real) -> tuple[PT, Vec[VDim]]:
        return self.p, np.zeros((self.v_dim,))

    @property
    def duration(self) -> Real:
        return self._duration
