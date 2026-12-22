from pathlib import Path
import numpy as np
import torch
from DLFS.core import Tensor
from DLFS.algorithms.multinomial_classification import train as train_dlfs
from pytorch import train as train_pytorch
from sklearn.datasets import fetch_openml

# Constant and Parameters
DATASET_CACHE = Path("mnist_70k.npz")
PERCENT_TEST = 0.15


def load_and_split_mnist_dataset():
    # Load dataset, preferring local cache if available
    if DATASET_CACHE.exists():
        with np.load(DATASET_CACHE) as data:
            X, y = data["X"], data["y"]
    else:
        # Use sklearn to load mnist datasets and convert labels to integers
        X, y = fetch_openml(
            "mnist_784",
            version=1,
            return_X_y=True,
            as_frame=False,
            cache=True,
        )
        X = X.astype(np.float32).reshape(-1, 784)  # (70000, 784)
        y = y.astype(np.int64).reshape(-1, 1)  # (70000, 1)
        np.savez(DATASET_CACHE, X=X, y=y)

    # Define percent of data used as test set (70,000 frames total)
    idx_split = np.rint(X.shape[0] * (1.0 - PERCENT_TEST)).astype(int)

    # Split intro train and test sets
    X_train, X_test = X[:idx_split], X[idx_split:]
    y_train, y_test = y[:idx_split], y[idx_split:]
    return X_train, X_test, y_train, y_test


def main():
    # Load datasets
    X_train, X_test, y_train_labels, y_test_labels = load_and_split_mnist_dataset()

    # Convert labels to one-hot encodings (0->9)
    y_train_flat = y_train_labels.ravel().astype(int)
    y_train = np.eye(10, dtype=np.float32)[y_train_flat]
    y_test_flat = y_test_labels.ravel().astype(int)
    y_test = np.eye(10, dtype=np.float32)[y_test_flat]

    # Calculate scaling parameters on training data
    X_mean, X_std = X_train.mean(axis=0), X_train.std(axis=0)
    X_std[X_std == 0] = 1
    y_mean, y_std = y_train.mean(), y_train.std()

    # Scale training data
    X_train_scaled = (X_train - X_mean) / X_std
    y_train_scaled = (y_train - y_mean) / y_std

    # Train the model using DLFS infra
    model_dlfs, trainer_dlfs = train_dlfs(
        X=Tensor(X_train_scaled),
        y=Tensor(y_train_scaled),
        epochs=100,
        batch_size=32,
        learning_rate=0.001,
    )

    # get weights and biases from model in non-scaled units
    layer = model_dlfs.mlp.layers[0]
    weights_dlfs = layer.W.data.squeeze() * y_std / X_std
    bias_dlfs = y_mean + y_std * layer.b.data[0, 0] - np.sum(weights_dlfs * X_mean)

    # Train the model using PyTorch infra
    """model_pytorch, trainer_pytorch = train_pytorch(
        X=X_train_scaled,
        y=y_train_scaled,
        epochs=100,
        batch_size=32,
        learning_rate=0.001,
    )"""

    # DLFS scaled test prediction and convert back to original units
    X_test_scaled = (X_test - X_mean) / X_std
    predictions_dlfs_scaled = model_dlfs.forward(Tensor(X_test_scaled))
    predictions_dlfs = predictions_dlfs_scaled * y_std + y_mean

    # Pytorch prediction and convert back to original units
    """X_test_pytorch = torch.as_tensor(X_test_scaled, dtype=torch.float32)
    with torch.no_grad():
        predictions_pytorch_scaled = model_pytorch(X_test_pytorch).squeeze().numpy()
    predictions_pytorch = predictions_pytorch_scaled * y_std + y_mean"""

    # Evaluations
    rmse_dlfs = np.sqrt(np.mean((predictions_dlfs.data.squeeze() - y_test) ** 2))
    """rmse_pytorch = np.sqrt(np.mean((predictions_pytorch - y_test) ** 2))
    weights_pytorch = model_pytorch.weights.detach().numpy().squeeze() * y_std / X_std
    bias_pytorch = (
        y_mean
        + y_std * model_pytorch.bias.detach().numpy()[0]
        - np.sum(weights_pytorch * X_mean)
    )"""

    # Results
    print("\nTraining results:")
    print("-------------------")
    print(f"DLFS weights: {weights_dlfs}")
    print(f"DLFS bias: {bias_dlfs}")
    print(f"DLFS test RMSE: {rmse_dlfs:.2f}")
    print("-------------------")
    print(f"PyTorch weights: {weights_pytorch}")
    print(f"PyTorch bias: {bias_pytorch}")
    print(f"PyTorch test RMSE: {rmse_pytorch:.2f}")
    print("-------------------")


if __name__ == "__main__":
    main()
