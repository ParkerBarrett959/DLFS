from ..engine import Tensor
from .module import Module


class Sequential(Module):
    """Representation of a sequential set of modules"""

    def __init__(self, modules: list[Module]):
        self.modules = modules

    def forward(self, X: Tensor) -> Tensor:
        for module in self.modules:
            X = module.forward(X)
        return X

    def parameters(self):
        return [p for module in self.modules for p in module.parameters()]
