from abc import ABC, abstractmethod
from typing import List
import numpy as np
from DLFS.core import Tensor, Activation, MLP, Model


class LinearRegression(Model):
    """Linear regression model"""

    def __init__(self, nin: int, nouts: list[int]):
        super().__init__()

        # initialize a linear MLP
        self.mlp = MLP(nin, nouts, activations=[Activation.NONE])

    def forward(self, X: Tensor) -> Tensor:
        """Execute a forward pass of the model"""
        return self.mlp.forward(X)

    def parameters(self):
        return self.mlp.parameters()
