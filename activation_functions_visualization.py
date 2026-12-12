import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ndtr

x = np.linspace(-5, 5, 500)

sigmoid = 1 / (1 + np.exp(-x))
tanh = np.tanh(x)
relu = np.maximum(0, x)
leaky_relu = np.where(x > 0, x, 0.01 * x)
gelu = x * ndtr(x)

plt.figure(figsize=(10, 6))

plt.plot(x, sigmoid, label="Sigmoid")
plt.plot(x, tanh, label="Tanh")
plt.plot(x, relu, label="ReLU")
plt.plot(x, leaky_relu, label="Leaky ReLU")
plt.plot(x, gelu, label="GELU")

plt.axhline(0, linewidth=0.8)
plt.axvline(0, linewidth=0.8)

plt.title("Activation Functions Comparison")
plt.xlabel("Input (z)")
plt.ylabel("Output f(z)")

plt.legend()
plt.grid(True)
plt.show()