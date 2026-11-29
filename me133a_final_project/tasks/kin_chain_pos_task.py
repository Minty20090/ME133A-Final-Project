from typing import Literal

import numpy as np

from hw5code.KinematicChain import KinematicChain, JointType
from me133a_final_project.tasks.task import Task
from me133a_final_project.types import Vec, AnyArray, Mat, Mat4x4, Vec3
from utils.TransformHelpers import T_from_Rp, p_from_T, R_from_T, ep, eR


class KinChainPosTask[QDim: int](Task[QDim, Vec3, Literal[3]]):
    def __init__(self,
                 kin_chain: KinematicChain, all_joints: list[str],
                 damping_gamma: float = 0, e_step_scale: float = 20):
        self.kin_chain = kin_chain
        self.used_joints = np.array([
            any(joint.name == name and joint.joint_type != JointType.FIXED
                for joint in self.kin_chain.chain)
            for name in all_joints
        ], dtype=bool)
        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> Vec3:
        p, _r, _jv, _jw = self.kin_chain.fkin(q[self.used_joints])
        return p

    def jac_fun(self, q: Vec[QDim]) -> Mat[Literal[3], QDim]:
        jac_v = np.zeros((3, self.used_joints.size))
        _p, _r, jv, _jw = self.kin_chain.fkin(q[self.used_joints])
        jac_v[:, self.used_joints] = jv
        return jac_v

    def err_fun(self, d: Vec3, c: Vec3) -> Vec3:
        return ep(d, c)
