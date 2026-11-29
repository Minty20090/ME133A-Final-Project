from __future__ import annotations
from typing import Literal, Any, TYPE_CHECKING

import numpy as np

from me133a_final_project.cart_prod import CartProd

type Real = int | float | np.float64
type Vec[Dim: int] = np.ndarray[tuple[Dim], np.dtype[np.float64]]
type Mat[CoDim: int, Dim: int] = np.ndarray[tuple[CoDim, Dim], np.dtype[np.float64]]
type AnyArray = Real | np.dtype[np.float64] | np.ndarray[tuple[Any, ...], np.dtype[np.float64]] | \
                CartProd[*tuple[AnyArray, ...]]

type Vec2 = Vec[Literal[2]]
type Vec3 = Vec[Literal[3]]
type Vec6 = Vec[Literal[6]]
type Mat3x3 = Mat[Literal[3], Literal[3]]
type Mat4x4 = Mat[Literal[4], Literal[4]]
type Mat6x6 = Mat[Literal[6], Literal[6]]
