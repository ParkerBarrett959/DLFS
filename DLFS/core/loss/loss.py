from abc import ABC, abstractmethod
import numpy as np
from ..engine import Tensor


class Loss(ABC):
    """Abstract class for defining loss functions"""

    @abstractmethod
    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        return self.forward(y_pred, y_true)


class MSELoss(Loss):
    """Mean Squared Error Loss Function"""

    def __init__(self):
        self.y_pred: Tensor | None = None
        self.y_true: Tensor | None = None

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        self.y_pred = y_pred
        self.y_true = y_true
        if y_true.shape != y_pred.shape:
            y_true = Tensor(y_true.data.reshape(y_pred.shape))
        diff = y_pred - y_true
        squared = diff**2
        return np.mean(0.5 * squared.sum() * (1.0 / y_pred.data.size))


class CrossEntropyLoss(Loss):
    """Cross-Entropy Loss Function"""

    def __init__(self):
        self.y_pred: Tensor | None = None  # probabilities from softmax
        self.y_true: Tensor | None = None

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        self.y_pred = y_pred
        self.y_true = y_true
        if y_true.shape != y_pred.shape:
            y_true = Tensor(y_true.data.reshape(y_pred.shape))
        return ((y_true * y_pred.log()).sum() * -1.0) / y_pred.shape[0]
