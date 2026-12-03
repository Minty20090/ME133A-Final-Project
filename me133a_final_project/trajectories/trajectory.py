from abc import ABC, abstractmethod

from me133a_final_project.types import Real, AnyArray, Vec


class Trajectory[PT: AnyArray, VDim: int](ABC):
    def __init__(self, t0: Real):
        self.t0 = t0

    @abstractmethod
    def compute(self, t: Real) -> tuple[PT, Vec[VDim]]: ...

    @property
    @abstractmethod
    def duration(self) -> Real: ...

    @property
    def tf(self) -> Real:
        return self.t0 + self.duration

    @property
    def start(self) -> tuple[PT, Vec[VDim]]:
        return self.compute(self.t0)

    @property
    def end(self) -> tuple[PT, Vec[VDim]]:
        return self.compute(self.tf)
