from torch.optim import Optimizer
from torch import nn
from torch.utils.data import DataLoader


class Trainer:
    """Runs the training loop for a PyTorch model."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: Optimizer,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.current_epoch = 0
        self.history: list[dict[str, float]] = []

    def fit(self, train_loader: DataLoader, epochs: int) -> None:
        for epoch in range(epochs):
            epoch_loss = 0.0
            total_samples = 0

            for features, targets in train_loader:
                self.optimizer.zero_grad()
                predictions = self.model(features)
                loss = self.criterion(predictions, targets)
                loss.backward()
                self.optimizer.step()

                batch_size = features.shape[0]
                epoch_loss += loss.item() * batch_size
                total_samples += batch_size

            self.current_epoch = epoch
            self.history.append({"loss": epoch_loss / total_samples})
