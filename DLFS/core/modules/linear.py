import numpy as np
from ..engine import Tensor
from .module import Module


class Linear(Module):
    """Representation of a linear neural net layer. Each column of W represents weights of a single neuron and each column of B represents the bias of a single neuron."""

    def __init__(self, nin: int, nout: int):
        # random initial weights and zero bias
        self.W = Tensor(np.random.randn(nin, nout) * np.sqrt(2.0 / nin))
        self.b = Tensor(np.zeros((1, nout)))

    def forward(self, X: Tensor) -> Tensor:
        return X @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]
