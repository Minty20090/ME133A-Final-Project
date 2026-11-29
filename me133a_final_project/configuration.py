from __future__ import annotations

import numpy as np

from typing import Any, cast

from me133a_final_project.tasks import Vec, AnyArray
from me133a_final_project.tasks.task import Task


# Shape typing: QDim = configuration space dimension
#   QDim = configuration space dimension
#   VDim = velocity space dimension (3d pos: 3, 3d rot: 3, 3d pos+rot: 6)
class Configuration[QDim: int, VDim: int]:
    # tasks listed by decreasing priority
    def __init__(self, tasks: list[Task[QDim, AnyArray, VDim]], q: Vec[QDim]):
        self.tasks = tasks
        self.q = q
        self.q_dim = self.q.size

    # p corresopnding to each task
    @property
    def ps(self) -> list[AnyArray]:
        return [task.fkin(self.q) for task in self.tasks]

    # optimal q_dot from target p_dot s
    def invert_targets(self, pds: list[Any], vds: list[Vec[VDim]]) -> Vec[QDim]:
        eye: Mat[QDim, QDim] = cast(Mat[QDim, QDim], np.eye(self.q_dim))
        q_dot: Vec[QDim] = np.zeros((self.q_dim,))
        for task, pd, vd in reversed(list(zip(self.tasks, pds, vds))):
            pc: AnyArray = task.fkin(self.q)
            err: Vec[VDim] = task.err_fun(pd, pc)
            vd_adjusted: Vec[VDim] = vd + task.e_step_scale * err
            jac: Mat[VDim, QDim] = task.jac_fun(self.q)
            jac_inv: Mat[QDim, VDim] = task.jac_inv(self.q)
            q_dot = jac_inv @ vd_adjusted + (eye - jac_inv @ jac) @ q_dot
        return q_dot

    # In place inverse kinematics step
    def ikin_step(self, pds: list[AnyArray], vds: list[Vec[VDim]], dt: float) -> Vec[QDim]:
        q_dot = self.invert_targets(pds, vds)
        self.q += dt * q_dot
        return q_dot
