from ..engine import Tensor
from .module import Module


class Relu(Module):
    """Representation of a Relu activation function layer."""

    def forward(self, X: Tensor) -> Tensor:
        return out.relu()

    def parameters(self):
        return []


class Softmax(Module):
    """Representation of a Softmax activation function layer."""

    def forward(self, X: Tensor) -> Tensor:
        return out.softmax()

    def parameters(self):
        return []
