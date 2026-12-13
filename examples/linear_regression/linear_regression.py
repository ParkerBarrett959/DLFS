import numpy as np
from DLFS.core import Tensor
from DLFS.algorithms.linear_regression import train

from sklearn.model_selection import train_test_split


def create_synthetic_dataset():
    # Generate synthetic feature data - this model takes house square footage and bedroom size and predicts price.
    sample_size = 10000
    square_footage = np.random.normal(loc=2000.0, scale=500.0, size=sample_size)
    bedrooms = np.random.normal(loc=3.0, scale=1.0, size=sample_size)
    X = np.column_stack((square_footage, bedrooms))

    # Generate true weights and bias
    w_true = np.array([150.0, 20000.0])
    b_true = 30000.0

    # Generate training data noise
    noise = np.random.normal(loc=0, scale=15000.0, size=sample_size)

    # Generate synthetic output data (home price)
    y = X @ w_true + b_true + noise
    return X, y


def main():
    # Generate synthetic dataset
    X, y = create_synthetic_dataset()

    # Standardize features for stability
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_standardized = (X - X_mean) / X_std

    # Standardize outputs for stability
    y_mean = y.mean()
    y_std = y.std()
    y_standardized = (y - y_mean) / y_std

    # Split standardized data into training and test groups
    X_train, X_test, y_train, y_test = train_test_split(
        X_standardized,
        y_standardized,
        test_size=0.2,
        random_state=42,
        stratify=y_standardized,
    )

    # Train the model using DLFS infra
    model_dlfs, trainer_dlfs = train(
        X=Tensor(X_train),
        y=Tensor(y_train),
        epochs=100,
        batch_size=32,
        learning_rate=0.001,
    )

    # Train the Model using Pytorch infra
    # TODO...

    # DLFS prediction and convert back to original units
    predictions_standardized_dlfs = model_dlfs.forward(Tensor(X_test))
    predictions_dlfs = predictions_standardized_dlfs * y_std + y_mean

    # Pytorch prediction and convert back to original units
    # TODO...

    # Evaluations
    mse_dlfs = np.mean((predictions_standardized_dlfs.data - y_test.data) ** 2)

    # Results
    print("\nTraining results:")
    print(f"DLFS MSE: {mse_dlfs}")
    # TODO...more metrics


if __name__ == "__main__":
    main()
