from .linear_regression import LinearRegression, train
from .multinomial_classification import (
    MultinomialClassification,
    train as train_multinomial,
)
from .trainer import Trainer

__all__ = [
    "LinearRegression",
    "MultinomialClassification",
    "Trainer",
    "train",
    "train_multinomial",
]
