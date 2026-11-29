from collections.abc import Callable

import numpy as np

from hw5code.KinematicChain import KinematicChain
from me133a_final_project.tasks.task import Task
from me133a_final_project.tasks import Vec, AnyArray, Mat, Mat4x4
from utils.TransformHelpers import T_from_Rp, p_from_T, R_from_T, ep, eR


class LinearTask[QDim: int, PDim: int](Task[QDim, Vec[PDim], PDim]):
    def __init__(self,
                 jac: Mat[PDim, QDim],
                 damping_gamma: float = 0,
                 e_step_scale: float = 20,
                 err_fun: Callable[[Vec[PDim], Vec[PDim]], Vec[PDim]] | None = None):
        self.jac = jac
        if err_fun is not None:
            self.err_fun = err_fun

        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> Vec[PDim]:
        return self.jac @ q

    def jac_fun(self, q: Vec[QDim]) -> Mat[PDim, QDim]:
        return self.jac

    def err_fun(self, d: Vec[PDim], c: Vec[PDim]) -> Vec[PDim]:
        return d - c
