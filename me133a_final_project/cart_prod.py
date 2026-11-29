from __future__ import annotations

from typing import Any


class CartProd[*T](tuple[*T]):
    def __add__(self, other: CartProd[*T]) -> CartProd[*T]:
        return CartProd((a + b for a, b in zip(self, other)))

    def __mul__(self, scale: Any) -> CartProd[*T]:
        return CartProd((a * scale for a in self))

    def __imul__(self, scale: Any) -> CartProd[*T]:
        return CartProd((scale * a for a in self))
