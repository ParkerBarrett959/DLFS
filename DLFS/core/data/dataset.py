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
