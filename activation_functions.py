import numpy as np


# Input values
z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])


# 1. Sigmoid
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# 2. Tanh
def tanh(x):
    return np.tanh(x)


# 3. ReLU
def relu(x):
    return np.maximum(0, x)


# 4. Leaky ReLU
def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)


# 5. GELU (exact)
def gelu(x):
    from scipy.special import ndtr
    return x * ndtr(x)


# 6. Softmax
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# Display results
print("Input:", z)
print("Sigmoid:", sigmoid(z))
print("Tanh:", tanh(z))
print("ReLU:", relu(z))
print("Leaky ReLU:", leaky_relu(z))
print("GELU:", gelu(z))
print("Softmax:", softmax(z))