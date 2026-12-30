from typing import List
import numpy as np
from DLFS.core.engine import Tensor
from DLFS.core.loss import CrossEntropyLoss
from DLFS.core.modules import Sequential, Linear, Relu, Softmax
from DLFS.core.optimizer import SGD
from DLFS.core.data import DataLoader, SupervisedLearningDataset
from DLFS.core.train import Trainer
from .callbacks import TrainingLogger


def train(
    X: Tensor,
    y: Tensor,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    shuffle: bool = True,
) -> tuple[Module, Trainer]:
    """Configure and execute multinomial classification"""

    # dataset
    dataset = SupervisedLearningDataset(X, y)

    # loader
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)

    # model
    model = Sequential(
        [
            Linear(X.shape[1], 128),
            Relu(),
            Linear(128, 64),
            Relu(),
            Linear(64, 10),
            Softmax(),
        ]
    )

    # loss
    criterion = CrossEntropyLoss()

    # optimizer
    optimizer = SGD(parameters=model.parameters(), lr=learning_rate)

    # callbacks
    callbacks = [TrainingLogger()]

    # trainer
    trainer = Trainer(
        model=model, criterion=criterion, optimizer=optimizer, callbacks=callbacks
    )

    # execute trainer
    trainer.fit(train_loader=train_loader, epochs=epochs)
    return model, trainer
