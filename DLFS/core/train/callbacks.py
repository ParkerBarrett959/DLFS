from abc import ABC
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from .trainer import Trainer


class Callback(ABC):
    """Interface for adding custom training lifecyle hooks"""

    def on_train_start(self, trainer: "Trainer") -> None:
        pass

    def on_epoch_start(self, trainer: "Trainer") -> None:
        pass

    def on_batch_start(self, trainer: "Trainer") -> None:
        pass

    def on_batch_end(self, trainer: "Trainer", logs: Dict[str, Any]) -> None:
        pass

    def on_epoch_end(self, trainer: "Trainer", logs: Dict[str, Any]) -> None:
        pass

    def on_train_end(self, trainer: "Trainer") -> None:
        pass


class SimpleLogger(Callback):
    """Log training progress"""

    def on_train_start(self, trainer: Trainer) -> None:
        print("Starting DLFS training...")

    def on_epoch_start(self, trainer: Trainer) -> None:
        pass

    def on_batch_start(self, trainer: Trainer) -> None:
        pass

    def on_batch_end(self, trainer: Trainer, logs: Dict[str, Any]) -> None:
        pass

    def on_epoch_end(self, trainer: Trainer, logs: Dict[str, Any]) -> None:
        print(f"Epoch {trainer.current_epoch + 1}: " f"Loss = {logs['loss']:.6f}")

    def on_train_end(self, trainer: Trainer) -> None:
        print("Training complete.")
