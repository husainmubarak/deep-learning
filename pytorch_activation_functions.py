import torch
import torch.nn as nn
import torch.nn.functional as F


# Input tensor
z = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

# Activation functions
print("Sigmoid:", torch.sigmoid(z))
print("Tanh:", torch.tanh(z))
print("ReLU:", F.relu(z))
print("Leaky ReLU:", F.leaky_relu(z, negative_slope=0.01))
print("GELU:", F.gelu(z))

# Softmax
print("Softmax:", F.softmax(z, dim=0))