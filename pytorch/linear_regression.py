import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .trainer import Trainer


class LinearRegression(nn.Module):
    """Linear regression with parameters and forward pass defined directly."""

    def __init__(self, n_features: int):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n_features, 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.weights + self.bias


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    shuffle: bool = True,
) -> tuple[LinearRegression, Trainer]:
    """Configure and train linear regression with PyTorch."""
    features = torch.as_tensor(X, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32)

    if features.ndim != 2 or features.shape[1] == 0:
        raise ValueError("X must be a 2D array with at least one feature")
    if features.shape[0] == 0 or targets.numel() != features.shape[0]:
        raise ValueError("X and y must contain the same non-zero number of samples")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    targets = targets.reshape(-1, 1)
    train_loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
    )
    model = LinearRegression(n_features=features.shape[1])
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    trainer = Trainer(model=model, criterion=criterion, optimizer=optimizer)
    trainer.fit(train_loader=train_loader, epochs=epochs)
    return model, trainer
