from __future__ import annotations

import numpy as np

from typing import Any, cast

from me133a_final_project.trajectories.trajectory import Trajectory
from me133a_final_project.types import Vec, AnyArray, Mat
from me133a_final_project.tasks.task import Task

type TargetLike = tuple[AnyArray, Vec[int]] | Trajectory[AnyArray, int]


# Shape typing: QDim = configuration space dimension
#   QDim = configuration space dimension
#   VDim = velocity space dimension (3d pos: 3, 3d rot: 3, 3d pos+rot: 6)
class Configuration[QDim: int]:
    # tasks listed by decreasing priority
    def __init__(self, tasks: list[Task[QDim, AnyArray, int]], q: Vec[QDim]):
        self.tasks = tasks
        self.q = q
        self.q_dim = self.q.size

    # p corresopnding to each task
    @property
    def ps(self) -> list[AnyArray]:
        return [task.fkin(self.q) for task in self.tasks]

    # optimal q_dot from target p_dot s
    def invert_targets(self, targets: list[TargetLike], t: float) -> Vec[QDim]:
        eye: Mat[QDim, QDim] = cast(Mat[QDim, QDim], np.eye(self.q_dim))
        q_dot: Vec[QDim] = np.zeros((self.q_dim,))
        for task, target in reversed(list(zip(self.tasks, targets))):
            pd, vd = target.compute(t) if isinstance(target, Trajectory) else target
            pc: AnyArray = task.fkin(self.q)
            err: Vec[int] = task.err_fun(pd, pc)
            vd_adjusted: Vec[int] = vd + task.e_step_scale * err
            jac: Mat[int, QDim] = task.jac_fun(self.q)
            jac_inv: Mat[QDim, int] = task.jac_inv(self.q)
            q_dot = jac_inv @ vd_adjusted + (eye - jac_inv @ jac) @ q_dot
        return q_dot

    # In place inverse kinematics step
    def ikin_step(self, targets: list[TargetLike], t: float, dt: float) -> Vec[QDim]:
        q_dot = self.invert_targets(targets, t)
        self.q += dt * q_dot
        return q_dot
