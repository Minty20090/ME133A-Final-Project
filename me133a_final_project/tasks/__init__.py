from __future__ import annotations
from typing import Literal, Any

import numpy as np

type Vec[Dim: int] = np.ndarray[tuple[Dim], np.dtype[np.float64]]
type Mat[CoDim: int, Dim: int] = np.ndarray[tuple[CoDim, Dim], np.dtype[np.float64]]
type AnyArray = float | np.dtype[np.float64] | np.ndarray[tuple[Any, ...], np.dtype[np.float64]] | \
                CartProd[*tuple[AnyArray, ...]]

type Vec2 = Vec[Literal[2]]
type Vec3 = Vec[Literal[3]]
type Vec6 = Vec[Literal[6]]
type Mat3x3 = Mat[Literal[3], Literal[3]]
type Mat4x4 = Mat[Literal[4], Literal[4]]
type Mat6x6 = Mat[Literal[6], Literal[6]]


class CartProd[*T](tuple[*T]):
    def __add__(self, other: CartProd[*T]) -> CartProd[*T]:
        return CartProd((a + b for a, b in zip(self, other)))

    def __mul__(self, scale: Any) -> CartProd[*T]:
        return CartProd((a * scale for a in self))

    def __imul__(self, scale: Any) -> CartProd[*T]:
        return CartProd((scale * a for a in self))
