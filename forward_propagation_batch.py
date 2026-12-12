import numpy as np


# Activation functions
def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Input 
X = np.array([
    [1.0, 2.0],
    [0.0, 1.0],
    [2.0, 1.0]
])

# Hidden layer parameters
W1 = np.array([
    [0.5, -1.0],
    [1.0,  0.5]
])

b1 = np.array([[0.0, 0.5]])

# Output layer parameters
W2 = np.array([
    [1.0],
    [-2.0]
])

b2 = np.array([[0.1]])


# Forward propagation
Z1 = X @ W1 + b1
A1 = relu(Z1)

Z2 = A1 @ W2 + b2
A2 = sigmoid(Z2)


# Display results
print("Input Shape:", X.shape)
print("Hidden Shape:", A1.shape)
print("Output Shape:", A2.shape)

print("\nFinal Predictions:")
print(A2)