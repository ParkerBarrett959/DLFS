import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .trainer import Trainer


class MultinomialClassification(nn.Module):
    """Multinomial classification model built with Pytorch primitives"""

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    shuffle: bool = True,
) -> tuple[MultinomialClassification, Trainer]:
    """Configure and train multinomial classification with PyTorch."""
    features = torch.as_tensor(X, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(features, targets),
        batch_size=batch_size,
        shuffle=shuffle,
    )
    model = MultinomialClassification(n_in=features.shape[1])
    criterion = nn.CrossEntropyLoss()  # performs softmax internally
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    trainer = Trainer(model=model, criterion=criterion, optimizer=optimizer)
    trainer.fit(train_loader=train_loader, epochs=epochs)
    return model, trainer
