from __future__ import annotations

from collections.abc import Callable

import numpy as np

from typing import Literal, Any

from hw5code.KinematicChain import KinematicChain
from utils.TrajectoryUtils import goto
from utils.TransformHelpers import ep, eR, Rotn

type Vec[Dim: int] = np.ndarray[tuple[Dim], np.dtype[np.float64]]
type Mat[CoDim: int, Dim: int] = np.ndarray[tuple[CoDim, Dim], np.dtype[np.float64]]


# Shape typing:
#   QDim = configuration space dimension
#   PDim = task space position dimension
#   RDim = task space orientation dimension
class Task[QDim: int, PDim: int, RDim: int]:
    # err_fun: eg. ep and eR in util.TransformHelpers.py
    def __init__(self,
                 fkin: Callable[[Vec[QDim]], tuple[Vec[PDim], Mat[RDim, RDim]]],
                 jac_fun: Callable[[Vec[QDim]], tuple[Mat[PDim, QDim], Mat[RDim, QDim]]],
                 err_fun: Callable[
                     [Vec[PDim], Mat[RDim, RDim], Vec[PDim], Mat[RDim, RDim]],
                     tuple[Vec[PDim], Vec[RDim]]
                 ],
                 damping_gamma: float = 0):
        self.fkin = fkin
        self.jac_fun = jac_fun
        self.err_fun = err_fun
        self.damping_gamma = damping_gamma

    @classmethod
    def p_from_kin_chain(cls, kin_chain: KinematicChain, q: Vec[QDim]) -> \
            tuple[Vec[PDim], Mat[RDim, RDim]]:
        ptip, Rtip, _Jv, _Jw = kin_chain.fkin(q)
        return ptip, Rtip

    @classmethod
    def jac_from_kin_chain(cls, kin_chain: KinematicChain, q: Vec[QDim]) -> \
            tuple[Mat[PDim, QDim], Mat[RDim, QDim]]:
        _ptip, _Rtip, Jv, Jw = kin_chain.fkin(q)
        return Jv, Jw

    @classmethod
    def combined_err(cls, pd: Vec[PDim], rd: Mat[RDim, RDim], p: Vec[PDim], r: Mat[RDim, RDim]) -> \
            tuple[Vec[PDim], Vec[RDim]]:
        return ep(pd, p), eR(rd, r)

    @classmethod
    def from_kin_chain(cls, kin_chain: KinematicChain):
        return cls(
            fkin=lambda q: cls.p_from_kin_chain(kin_chain, q),
            jac_fun=lambda q: cls.jac_from_kin_chain(kin_chain, q),
            err_fun=lambda pd, rd, p, r: cls.combined_err(pd, rd, p, r)
        )

    @staticmethod
    def _add_fun[**P, *Ts](f: Callable[P, tuple[*Ts]], g: Callable[P, tuple[*Ts]]) -> \
            Callable[P, tuple[*Ts]]:
        def new_fun(*args: P.args, **kwargs: P.kwargs) -> tuple[*Ts]:
            return tuple(a + b for a, b in zip((f(*args, **kwargs), g(*args, **kwargs))))

        return new_fun

    @staticmethod
    def _sub_fun[**P, *Ts](f: Callable[P, tuple[*Ts]], g: Callable[P, tuple[*Ts]]) -> \
            Callable[P, tuple[*Ts]]:
        def new_fun(*args: P.args, **kwargs: P.kwargs) -> tuple[*Ts]:
            return tuple(a - b for a, b in zip((f(*args, **kwargs), g(*args, **kwargs))))

        return new_fun

    @staticmethod
    def _scale_fun[**P, *Ts](f: Callable[P, tuple[*Ts]], scale: float) -> Callable[P, tuple[*Ts]]:
        def new_fun(*args: P.args, **kwargs: P.kwargs) -> tuple[*Ts]:
            return tuple(a * scale for a in f(*args, **kwargs))

        return new_fun

    def __add__(self, other: Task[QDim, PDim, RDim]) -> Task[QDim, PDim, RDim]:
        return Task(
            Task._add_fun(self.fkin, other.fkin),
            Task._add_fun(self.jac_fun, other.jac_fun),
            Task._add_fun(self.err_fun, other.err_fun),
            damping_gamma=self.damping_gamma  # idk; can't really combine these two
        )

    def __sub__(self, other: Task[QDim, PDim, RDim]) -> Task[QDim, PDim, RDim]:
        return Task(
            Task._sub_fun(self.fkin, other.fkin),
            Task._sub_fun(self.jac_fun, other.jac_fun),
            Task._sub_fun(self.err_fun, other.err_fun),
            damping_gamma=self.damping_gamma  # idk; can't really combine these two
        )

    def __mul__(self, scale: float) -> Task[QDim, PDim, RDim]:
        return Task(
            Task._scale_fun(self.fkin, scale),
            Task._scale_fun(self.jac_fun, scale),
            Task._scale_fun(self.err_fun, scale),
            # ignore the sketchy math; we can pretend gamma is a distance, like in lecture
            damping_gamma=self.damping_gamma * scale
        )

    def stacked_jac(self, q: Vec[QDim]) -> Mat[Any, QDim]:
        return np.concat(*self.jac_fun(q))

    def jac_inv(self, q: Vec[QDim]) -> Mat[QDim, Any]:
        jac = self.stacked_jac(q)
        if self.damping_gamma == 0:
            return np.linalg.pinv(jac)
        else:
            p_dim = jac.shape[0]
            return np.linalg.inv(jac.T @ jac + self.damping_gamma ** 2 * np.eye(p_dim)) * jac.T

    def jac_svd(self, q: Vec[QDim]) -> tuple[
        Mat[PDim, PDim],
        Mat[PDim, QDim],
        Mat[QDim, QDim]
    ]:
        jac = self.stacked_jac(q)
        u, sing, v_t = np.linalg.svd(jac)
        sigma = np.zeros(jac.shape)
        sigma[np.diag_indices(sing.size)] = sing
        return u, sigma, v_t


# Shape typing: QDim = configuration space dimension
class Configuration[QDim: int]:
    # tasks listed by decreasing priority
    def __init__(self, tasks: list[Task[QDim, Any, Any]], q: Vec[QDim]):
        self.tasks = tasks
        self.q = q
        self.q_dim = self.q.size

    # p corresopnding to each task
    @property
    def ps(self) -> list[tuple[Vec[Any], Mat[Any, Any]]]:
        return [task.fkin(self.q) for task in self.tasks]

    # optimal q_dot from target p_dot s
    def invert_targets(self,
                       pds: list[tuple[Vec[Any], Mat[Any, Any]]],
                       vds: list[tuple[Vec[Any], Vec[Any]]],
                       e_step_scale: float = 20) -> Vec[QDim]:
        eye: Mat[QDim, QDim] = np.eye(self.q_dim)
        q_dot: Vec[QDim] = np.zeros((self.q_dim,))
        for task, (pd, rd), (vd, wd) in reversed(list(zip(self.tasks, pds, vds))):
            p, r = task.fkin(self.q)
            p_err, r_err = task.err_fun(pd, rd, p, r)
            vd_adjusted = vd + e_step_scale * p_err,
            rd_adjusted = rd @ Rotn(r_err / np.linalg.norm(r_err),
                                    e_step_scale * np.linalg.norm(r_err))
            jac = task.stacked_jac(self.q)
            jac_inv = task.jac_inv(self.q)
            q_dot = jac_inv @ np.concat(vd_adjusted, rd_adjusted) + (eye - jac_inv @ jac) @ q_dot
        return q_dot

    # In place inverse kins step; e_step_scale is lambda
    def ikin_step(self,
                  pds: list[tuple[Vec[Any], Mat[Any, Any]]],
                  vds: list[tuple[Vec[Any], Vec[Any]]],
                  dt: float, e_step_scale: float = 20) -> None:
        self.q += dt * self.invert_targets(pds, vds, e_step_scale)
