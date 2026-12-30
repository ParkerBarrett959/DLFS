from abc import ABC, abstractmethod
from typing import List
from ..engine import Tensor


class Optimizer(ABC):
    """Updates model based on loss (gradients)"""

    def __init__(self, parameters: List[Tensor], lr: float = 0.001):
        self.parameters = parameters
        self.lr = lr

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

    @abstractmethod
    def step(self) -> None:
        """Update internal model parameters"""
        pass


class SGD(Optimizer):
    """Stochastic gradient descent optimizer"""

    def __init__(self, parameters: List[Tensor], lr: float = 0.01):
        super().__init__(parameters, lr)

    def step(self) -> None:
        """Update internal model parameters"""
        for parameter in self.parameters:
            parameter.data -= self.lr * parameter.grad
