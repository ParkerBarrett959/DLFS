from typing import List
import numpy as np
from DLFS.core import Loss, Tensor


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
