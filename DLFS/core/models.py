from abc import ABC, abstractmethod
from typing import List
import numpy as np
from .nn import Tensor


class Model(ABC):
    """Abstract class defining the network architecture and forward pass"""

    @abstractmethod
    def forward(self, X: Tensor) -> Tensor:
        """Execute a forward pass of the model"""
        pass

    def __call__(self, X: Tensor) -> Tensor:
        return self.forward(x)

    @abstractmethod
    def parameters(self) -> List[Tensor]:
        """Return a list of the models parameters"""
        pass
