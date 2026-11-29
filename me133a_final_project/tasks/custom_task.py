from collections.abc import Callable

from me133a_final_project.tasks.task import Task
from me133a_final_project.tasks import Vec, AnyArray, Mat


class CustomTask[QDim: int, PT: AnyArray, VDim: int](Task[QDim, PT, VDim]):
    def __init__(self,
                 fkin: Callable[[Vec[QDim]], PT],
                 jac_fun: Callable[[Vec[QDim]], Mat[VDim, QDim]],
                 err_fun: Callable[[PT, PT], Vec[VDim]],
                 damping_gamma: float = 0,
                 e_step_scale: float = 20):
        self._fkin = fkin
        self._jac_fun = jac_fun
        self._err_fun = err_fun

        super().__init__(damping_gamma=damping_gamma, e_step_scale=e_step_scale)

    def fkin(self, q: Vec[QDim]) -> PT:
        return self._fkin(q)

    def jac_fun(self, q: Vec[QDim]) -> Mat[VDim, QDim]:
        return self._jac_fun(q)

    def err_fun(self, d: PT, c: PT) -> Vec[VDim]:
        return self._err_fun(d, c)
