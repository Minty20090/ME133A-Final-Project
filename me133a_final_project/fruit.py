from enum import StrEnum
from typing import Self

import numpy as np

from me133a_final_project.types import Vec3, Real


class FruitType(StrEnum):
    APPLE = "apple"
    ORANGE = "orange"
    WATERMELON = "watermelon"


class Fruit:
    def __init__(self, fruit_type: FruitType, t0: Real, p0: Vec3, v0: Vec3, g: Real = 9.81):
        self.fruit_type = fruit_type
        self.t0 = t0
        self.p0 = p0
        self.v0 = v0
        self.g = np.array([0, 0, 1]) * g

    def p(self, t: Real) -> Vec3:
        dt: Real = t - self.t0
        return self.p0 + dt * self.v0 - self.g * dt ** 2 / 2

    def v(self, t: Real) -> Vec3:
        dt: Real = t - self.t0
        return self.v0 - self.g * dt

    # closest intercept at a constant acceleration (relative to gravity; i.e. constant force)
    def closest_intercept_t(self, sword_t0: Real, sword_p0: Vec3, sword_v0: Vec3,
                            a_max: Real) -> Real:
        delta_p0 = self.p(sword_t0) - sword_p0
        delta_v0 = self.v(sword_t0) - sword_v0
        # TODO blugh math is anoyhing

