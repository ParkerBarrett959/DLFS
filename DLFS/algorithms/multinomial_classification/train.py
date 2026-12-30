from typing import List
import numpy as np
from DLFS.core import Trainer, DataLoader, Tensor, Activation
from DLFS.core.loss import CrossEntropyLoss
from DLFS.core.optimizer import SGD
from .model import MultinomialClassification
from .dataset import MultinomialClassificationDataset
from .callbacks import TrainingLogger


def train(
    X: Tensor,
    y: Tensor,
    epochs: int = 100,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    shuffle: bool = True,
) -> tuple[MultinomialClassification, Trainer]:
    """Configure and execute multinomial classification"""

    # dataset
    dataset = MultinomialClassificationDataset(X, y)

    # loader
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)

    # model
    model = MultinomialClassification(
        nin=X.shape[1],
        nouts=[128, 64, 10],
        activations=[Activation.RELU, Activation.RELU, Activation.SOFTMAX],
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
