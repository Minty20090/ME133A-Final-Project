from __future__ import annotations

from collections.abc import Callable

import numpy as np

from typing import Literal, Any

from hw5code.KinematicChain import KinematicChain
from utils.TrajectoryUtils import goto
from utils.TransformHelpers import ep, eR

type Vec[Dim: int] = np.ndarray[tuple[Dim], np.dtype[np.float64]]
type Mat[CoDim: int, Dim: int] = np.ndarray[tuple[CoDim, Dim], np.dtype[np.float64]]


# Shape typing: QDim = configuration space dimension; PDim = task space dimension
class Task[QDim: int, PDim: int]:
    # err_fun: eg. ep and eR in util.TransformHelpers.py
    def __init__(self,
                 fkin: Callable[[Vec[QDim]], Vec[PDim]],
                 jac_fun: Callable[[Vec[QDim]], Mat[PDim, QDim]],
                 err_fun: Callable[[Vec[PDim], Vec[PDim]], Vec[PDim]],
                 damping_gamma: float = 0):
        self.fkin = fkin
        self.jac_fun = jac_fun
        self.err_fun = err_fun
        self.damping_gamma = damping_gamma

    @classmethod
    def p_from_kin_chain(cls, kin_chain: KinematicChain, q: Vec[QDim]) -> Vec[PDim]:
        ptip, Rtip, _Jv, _Jw = kin_chain.fkin(q)
        return np.concat(ptip, Rtip)

    @classmethod
    def jac_from_kin_chain(cls, kin_chain: KinematicChain, q: Vec[QDim]) -> Mat[PDim, QDim]:
        _ptip, _Rtip, Jv, Jw = kin_chain.fkin(q)
        return np.concat(Jv, Jw)

    @classmethod
    def combined_err(cls, target: Vec[PDim], p: Vec[PDim]) -> Vec[PDim]:
        return np.concat(ep(target, p), eR(target, p))

    @classmethod
    def from_kin_chain(cls, kin_chain: KinematicChain):
        return cls(
            fkin=lambda q: cls.p_from_kin_chain(kin_chain, q),
            jac_fun=lambda q: cls.jac_from_kin_chain(kin_chain, q),
            err_fun=lambda target, p: cls.combined_err(target, p)
        )

    def __add__(self, other: Task[QDim, PDim]) -> Task[QDim, PDim]:
        return Task(
            lambda q: self.fkin(q) + other.fkin(q),
            lambda q: self.jac_fun(q) + other.jac_fun(q),
            lambda target, p: self.err_fun(target, p) + other.err_fun(target, p),
            damping_gamma=self.damping_gamma  # idk; can't really combine these two
        )

    def __sub__(self, other: Task[QDim, PDim]) -> Task[QDim, PDim]:
        return Task(
            lambda q: self.fkin(q) - other.fkin(q),
            lambda q: self.jac_fun(q) - other.jac_fun(q),
            lambda target, p: self.err_fun(target, p) - other.err_fun(target, p),
            damping_gamma=self.damping_gamma  # idk; can't really combine these two
        )

    def __mul__(self, scale: float) -> Task[QDim, PDim]:
        return Task(
            lambda q: self.fkin(q) * scale,
            lambda q: self.jac_fun(q) * scale,
            lambda target, p: self.err_fun(target, p) * scale,
            # ignore the sketchy math; we can pretend gamma is a distance, like in lecture
            damping_gamma=self.damping_gamma * scale
        )

    def jac_inv(self, q: Vec[QDim]) -> Mat[QDim, PDim]:
        if self.damping_gamma == 0:
            return np.linalg.pinv(self.jac_fun(q))
        else:
            jac = self.jac_fun(q)
            p_dim = jac.shape[0]
            return np.linalg.inv(jac.T @ jac + self.damping_gamma ** 2 * np.eye(p_dim)) * jac.T

    def jac_svd(self, q: Vec[QDim]) -> tuple[
        Mat[PDim, PDim],
        Mat[PDim, QDim],
        Mat[QDim, QDim]
    ]:
        jac = self.jac_fun(q)
        u, sing, v_t = np.linalg.svd(jac)
        sigma = np.zeros(jac.shape)
        sigma[np.diag_indices(sing.size)] = sing
        return u, sigma, v_t


# Shape typing: QDim = configuration space dimension
class Configuration[QDim: int]:
    # tasks listed by decreasing priority
    def __init__(self, tasks: list[Task[QDim, Any]], q: Vec[QDim]):
        self.tasks = tasks
        self.q = q
        self.q_dim = self.q.size

    # p corresopnding to each task
    @property
    def ps(self) -> list[Vec[Any]]:
        return [task.fkin(self.q) for task in self.tasks]

    # optimal q_dot from target p_dot s
    def invert_targets(self, pds: list[Vec[Any]], vds: list[Vec[Any]],
                       e_step_scale: float = 20) -> Vec[QDim]:
        eye: Mat[QDim, QDim] = np.eye(self.q_dim)
        q_dot: Vec[QDim] = np.zeros((self.q_dim,))
        for task, pd, vd in reversed(list(zip(self.tasks, pds, vds))):
            p = task.fkin(self.q)
            err = task.err_fun(pd, p)
            vd_adjusted = vd + e_step_scale * err
            jac = task.jac_fun(self.q)
            jac_inv = task.jac_inv(self.q)
            q_dot = jac_inv @ vd_adjusted + (eye - jac_inv @ jac) @ q_dot
        return q_dot

    # In place inverse kins step; e_step_scale is lambda
    def ikin_step(self, pds: list[Vec[Any]], vds: list[Vec[Any]], dt: float,
                  e_step_scale: float = 20) -> None:
        self.q += dt * self.invert_targets(pds, vds, e_step_scale)
