from __future__ import annotations

from abc import ABC, abstractmethod
from numbers import Real

import numpy as np

from me133a_final_project.types import AnyArray, Vec, Mat, CartProd


# Shape typing:
#   QDim = configuration space dimension
#   PT = task space type (3d pos: Vec[3], 3d rot: Mat[3, 3], 3d pos+rot: Mat[4, 4])
#   VDim = velocity space dimension (3d pos: 3, 3d rot: 3, 3d pos+rot: 6)
class Task[QDim: int, PT: AnyArray, VDim: int](ABC):
    # e_step_scale: lambda (error correction gain)
    def __init__(self, damping_gamma: float = 0, e_step_scale: float = 20):
        self.damping_gamma = damping_gamma
        self.e_step_scale = e_step_scale

    @abstractmethod
    def fkin(self, q: Vec[QDim]) -> PT:
        ...

    @abstractmethod
    def jac_fun(self, q: Vec[QDim]) -> Mat[VDim, QDim]:
        ...

    # eg. ep and eR in util.TransformHelpers.py
    @abstractmethod
    def err_fun(self, d: PT, c: PT) -> Vec[VDim]:
        ...

    def jac_inv(self, q: Vec[QDim]) -> Mat[QDim, VDim]:
        jac = self.jac_fun(q)
        if self.damping_gamma == 0:
            return np.linalg.pinv(jac)
        else:
            q_dim = jac.shape[1]
            return np.linalg.inv(jac.T @ jac + self.damping_gamma ** 2 * np.eye(q_dim)) @ jac.T

    def jac_svd(self, q: Vec[QDim]) -> tuple[Mat[VDim, VDim], Mat[VDim, QDim], Mat[QDim, QDim]]:
        jac = self.jac_fun(q)
        u, sing, v_t = np.linalg.svd(jac)
        sigma = np.zeros(jac.shape)
        sigma[np.diag_indices(sing.size)] = sing
        return u, sigma, v_t

    def condition_num(self, q: Vec[QDim], scales: Vec[VDim]) -> np.float64:
        jac = self.jac_fun(q) * scales[:, np.newaxis]
        return np.linalg.cond(jac)

    # Task on the cartesian product
    def __and__[OtherPT: AnyArray](self, other: Task[QDim, OtherPT, int]) -> \
            Task[QDim, CartProd[PT, OtherPT], int]:
        from me133a_final_project.tasks.prod_task import ProdTask
        return ProdTask(
            self, other,
            damping_gamma=self.damping_gamma, e_step_scale=self.e_step_scale
        )

    def __add__(self, other: Task[QDim, PT, VDim]) -> Task[QDim, PT, VDim]:
        from me133a_final_project.tasks.linear_combination_task import LinearCombinationTask
        return LinearCombinationTask((self, other), (1, 1))

    def __sub__(self, other: Task[QDim, PT, VDim]) -> Task[QDim, PT, VDim]:
        from me133a_final_project.tasks.linear_combination_task import LinearCombinationTask
        return LinearCombinationTask((self, other), (1, -1))

    def __neg__(self) -> Task[QDim, PT, VDim]:
        from me133a_final_project.tasks.linear_combination_task import LinearCombinationTask
        return LinearCombinationTask((self,), (-1,))

    def __mul__(self, scale: Real) -> Task[QDim, PT, VDim]:
        from me133a_final_project.tasks.linear_combination_task import LinearCombinationTask
        return LinearCombinationTask((self,), (scale,))

    def __truediv__(self, scale: Real) -> Task[QDim, PT, VDim]:
        from me133a_final_project.tasks.linear_combination_task import LinearCombinationTask
        return LinearCombinationTask((self,), (1 / scale,))
