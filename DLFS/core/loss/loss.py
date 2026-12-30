from abc import ABC, abstractmethod
from ..nn import Tensor


class Loss(ABC):
    """Abstract class for defining loss functions"""

    @abstractmethod
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return self.forward(y_pred, y_true)
