import numpy as np


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


# Actual values
y_true = np.array([3.0, 5.0, 2.0])

# Predicted values
y_pred = np.array([2.0, 5.0, 4.0])


print("MSE:", mean_squared_error(y_true, y_pred))
print("MAE:", mean_absolute_error(y_true, y_pred))


def binary_cross_entropy(y_true, y_pred):

    eps = 1e-7

    # Prevent log(0)
    y_pred = np.clip(
        y_pred,
        eps,
        1 - eps
    )

    loss = -(
        y_true * np.log(y_pred)
        +
        (1 - y_true) * np.log(1 - y_pred)
    )

    return np.mean(loss)


# Actual labels
y_true = np.array([1, 0, 1, 1])

# Predicted probabilities
y_pred = np.array([0.9, 0.2, 0.8, 0.7])


print("BCE:", binary_cross_entropy(y_true, y_pred))


def categorical_cross_entropy(y_true, y_pred):

    eps = 1e-7

    # Prevent log(0)
    y_pred = np.clip(
        y_pred,
        eps,
        1.0
    )

    loss = -np.sum(y_true * np.log(y_pred), axis=1)

    return np.mean(loss)


# One-hot encoded labels
y_true = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

# Predicted probabilities
y_pred = np.array([
    [0.8, 0.1, 0.1],
    [0.2, 0.6, 0.2],
    [0.1, 0.2, 0.7]
])


print("CCE:", categorical_cross_entropy(y_true, y_pred))