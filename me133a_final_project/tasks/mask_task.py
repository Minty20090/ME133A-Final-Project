import numpy as np

from hw5code.KinematicChain import KinematicChain
from me133a_final_project.tasks.task import Task
from me133a_final_project.tasks import Vec, AnyArray, Mat, Mat4x4, CartProd
from utils.TransformHelpers import T_from_Rp, p_from_T, R_from_T, ep, eR

type PT = CartProd[*tuple[AnyArray, ...]]


class MaskTask[QDim: int](Task[QDim, PT, int]):
    def __init__(self,
                 *parent_task: Task[QDim, AnyArray, int],
                 damping_gamma: float = 0,
                 e_step_scale: float = 20):
        self.sub_tasks = sub_tasks

        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> PT:
        return CartProd([sub_task.fkin(q) for sub_task in self.sub_tasks])

    def jac_fun(self, q: Vec[QDim]) -> Mat[int, QDim]:
        return np.vstack([sub_task.jac_fun(q) for sub_task in self.sub_tasks])

    def err_fun(self, d: PT, c: PT) -> Vec[int]:
        return np.concatenate(
            [sub_task.err_fun(pd, pc) for sub_task, pd, pc in zip(self.sub_tasks, d, c)]
        )
