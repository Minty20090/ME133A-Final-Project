from collections.abc import Callable, Iterable
from numbers import Real

import numpy as np

from hw5code.KinematicChain import KinematicChain
from me133a_final_project.tasks.task import Task
from me133a_final_project.types import Vec, AnyArray, Mat, Mat4x4
from utils.TransformHelpers import T_from_Rp, p_from_T, R_from_T, ep, eR


class LinearCombinationTask[QDim: int, PT: AnyArray, VDim: int](Task[QDim, PT, VDim]):
    def __init__(self, sub_tasks: Iterable[Task[QDim, PT, VDim]], weights: Iterable[Real],
                 damping_gamma: float = 0, e_step_scale: float = 20):
        self.sub_tasks = sub_tasks
        self.weights = weights

        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> PT:
        return sum(
            sub_task.fkin(q) * weight
            for sub_task, weight in zip(self.sub_tasks, self.weights)
        )

    def jac_fun(self, q: Vec[QDim]) -> Mat[VDim, QDim]:
        return sum(
            sub_task.jac_fun(q) * weight
            for sub_task, weight in zip(self.sub_tasks, self.weights)
        )

    def err_fun(self, d: PT, c: PT) -> Vec[VDim]:
        return sum(
            sub_task.err_fun(d, c) * weight
            for sub_task, weight in zip(self.sub_tasks, self.weights)
        )
