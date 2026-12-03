from collections import deque
from collections.abc import Collection
from typing import Iterator

from me133a_final_project.fruit import Fruit
from me133a_final_project.types import Real


class FruitQueue(Collection[Fruit]):
    def __init__(self, max_a: Real):
        self.max_a = max_a
        self.fruit: deque[Fruit] = deque()

    def __len__(self) -> int:
        return len(self.fruit)

    def __iter__(self) -> Iterator[Fruit]:
        return iter(self.fruit)

    def __contains__(self, x: Fruit, /) -> bool:
        return x in self.fruit

    def push(self, fruit: Fruit) -> None:
        self.fruit.append(fruit)

    def pop(self) -> Fruit:
        return self.fruit.popleft()
