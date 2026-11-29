from typing import Literal

import numpy as np

from hw5code.KinematicChain import KinematicChain
from me133a_final_project.tasks.task import Task
from me133a_final_project.tasks import Vec, AnyArray, Mat, Mat4x4
from utils.TransformHelpers import T_from_Rp, p_from_T, R_from_T, ep, eR


class KinChainTransformTask[QDim: int](Task[QDim, Mat4x4, Literal[6]]):
    def __init__(self,
                 kin_chain: KinematicChain,
                 damping_gamma: float = 0, e_step_scale: float = 20):
        self.kin_chain = kin_chain
        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> Mat4x4:
        p, r, _jv, _jw = self.kin_chain.fkin(q)
        return T_from_Rp(r, p)

    def jac_fun(self, q: Vec[QDim]) -> Mat[Literal[6], QDim]:
        _p, _r, jv, jw = self.kin_chain.fkin(q)
        return np.vstack((jv, jw))

    def err_fun(self, d: Mat4x4, c: Mat4x4) -> Vec[Literal[6]]:
        pd, rd = p_from_T(d), R_from_T(d)
        pc, rc = p_from_T(c), R_from_T(c)
        return np.concatenate((ep(pd, pc), eR(rd, rc)))
