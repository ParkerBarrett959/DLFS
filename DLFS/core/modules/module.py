from abc import ABC, abstractmethod
from typing import List
from ..engine import Tensor


class Module(ABC):
    """Abstract class defining a single module in the neural network"""

    @abstractmethod
    def forward(self, X: Tensor) -> Tensor:
        """Execute a forward pass of the module"""
        pass

    def __call__(self, X: Tensor) -> Tensor:
        return self.forward(x)

    @abstractmethod
    def parameters(self) -> List[Tensor]:
        """Return a list of the module parameters"""
        pass
