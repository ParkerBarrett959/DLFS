import numpy as np
import torch
from DLFS.core.engine import Tensor
from DLFS.algorithms.linear_regression import train as train_dlfs
from pytorch import train as train_pytorch

from sklearn.model_selection import train_test_split

# True weights and biases
w_true = np.array([150.0, 20000.0])
b_true = 30000.0


def create_synthetic_dataset():
    # Generate synthetic feature data - this model takes house square footage and bedroom size and predicts price.
    sample_size = 10000
    square_footage = np.random.normal(loc=2000.0, scale=500.0, size=sample_size)
    bedrooms = np.random.normal(loc=3.0, scale=1.0, size=sample_size)
    X = np.column_stack((square_footage, bedrooms))

    # Generate training data noise
    noise = np.random.normal(loc=0, scale=15000.0, size=sample_size)

    # Generate synthetic output data (home price)
    y = X @ w_true + b_true + noise

    # Split intro train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


def main():
    # Generate synthetic training and test datasets
    X_train, X_test, y_train, y_test = create_synthetic_dataset()

    # Calculate scaling parameters on training data
    X_mean, X_std = X_train.mean(axis=0), X_train.std(axis=0)
    y_mean, y_std = y_train.mean(), y_train.std()

    # Scale training data
    X_train_scaled = (X_train - X_mean) / X_std
    y_train_scaled = (y_train - y_mean) / y_std

    # Train the model using DLFS infra
    model_dlfs, trainer_dlfs = train_dlfs(
        X=Tensor(X_train_scaled),
        y=Tensor(y_train_scaled),
        epochs=20,
        batch_size=32,
        learning_rate=0.001,
    )

    # get weights and biases from model in non-scaled units
    params = model_dlfs.parameters()
    weights_dlfs = params[0].data.squeeze() * y_std / X_std
    bias_dlfs = y_mean + y_std * params[1].data[0, 0] - np.sum(weights_dlfs * X_mean)

    # Train the model using PyTorch infra
    model_pytorch, trainer_pytorch = train_pytorch(
        X=X_train_scaled,
        y=y_train_scaled,
        epochs=20,
        batch_size=32,
        learning_rate=0.001,
    )

    # DLFS scaled test prediction and convert back to original units
    X_test_scaled = (X_test - X_mean) / X_std
    predictions_dlfs_scaled = model_dlfs.forward(Tensor(X_test_scaled))
    predictions_dlfs = predictions_dlfs_scaled * y_std + y_mean

    # Pytorch prediction and convert back to original units
    X_test_pytorch = torch.as_tensor(X_test_scaled, dtype=torch.float32)
    with torch.no_grad():
        predictions_pytorch_scaled = model_pytorch(X_test_pytorch).squeeze().numpy()
    predictions_pytorch = predictions_pytorch_scaled * y_std + y_mean

    # Evaluations
    rmse_dlfs = np.sqrt(np.mean((predictions_dlfs.data.squeeze() - y_test) ** 2))
    rmse_pytorch = np.sqrt(np.mean((predictions_pytorch - y_test) ** 2))
    weights_pytorch = model_pytorch.weights.detach().numpy().squeeze() * y_std / X_std
    bias_pytorch = (
        y_mean
        + y_std * model_pytorch.bias.detach().numpy()[0]
        - np.sum(weights_pytorch * X_mean)
    )

    # Results
    print("\nTraining results:")
    print("-------------------")
    print(f"True weights: {w_true}")
    print(f"True bias: {b_true}")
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
