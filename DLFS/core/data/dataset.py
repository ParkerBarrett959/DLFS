from abc import ABC, abstractmethod
from typing import Iterator, Tuple
import numpy as np


class Dataset(ABC):
    """Abstract base class for dataset containers"""

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        pass


class SupervisedLearningDataset(Dataset):
    """Dataset container for supervised learning problems"""

    def __init__(self, X: Tensor, y: Tensor):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.X.data[idx, :], self.y.data[idx]
