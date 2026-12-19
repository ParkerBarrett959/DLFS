from abc import ABC, abstractmethod
from typing import List
import numpy as np
from DLFS.core import Tensor, Activation, MLP, Model


class MultinomialClassification(Model):
    """Multinomial Classification model"""

    def __init__(self, nin: int, nouts: list[int], activations: list[Activation]):
        super().__init__()

        # initialize an MLP
        assert len(nouts) == len(
            activations
        ), f"Expected layer outputs to equal activation count."
        self.mlp = MLP(nin, nouts, activations=activations)

    def forward(self, X: Tensor) -> Tensor:
        """Execute a forward pass of the model"""
        return self.mlp.forward(X)

    def parameters(self):
        return self.mlp.parameters()
