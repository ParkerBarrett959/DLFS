from enum import Enum
from typing import assert_never
import numpy as np
from .engine import Tensor


class Activation(Enum):
    NONE = 1
    RELU = 2
    SOFTMAX = 3


class Layer:
    """Representation of a neural net layer. Each column of W represents weights of a single neuron and each column of B represents the bias of a single neuron."""

    def __init__(self, nin: int, nout: int, activation: Activation = Activation.NONE):
        # random initial weights and zero bias
        self.W = Tensor(np.random.randn(nin, nout) * np.sqrt(2.0 / nin))
        self.b = Tensor(np.zeros((1, nout)))
        self.activation = activation

    def forward(self, X: Tensor) -> Tensor:
        out = X @ self.W + self.b
        match self.activation:
            case Activation.NONE:
                return out
            case Activation.RELU:
                return out.relu()
            case Activation.SOFTMAX:
                return out.exp() / (out.exp()).sum()
            case _ as unreachable:
                assert_never(unreachable)

    def parameters(self):
        return [self.W, self.b]


class MLP:
    """Representation of a multi-layer perceptron"""

    def __init__(self, nin: int, nouts: list[int], activations: list[Activation]):
        """nouts is the output of each layer from input to output"""
        assert len(nouts) == len(
            activations
        ), f"Expected activation count to equal layers"

        sz = [nin] + nouts
        self.layers = [
            Layer(sz[i], sz[i + 1], activation=(activations[i], Activation.NONE))
            for i in range(len(nouts))
        ]

    def forward(self, X) -> Tensor:
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
