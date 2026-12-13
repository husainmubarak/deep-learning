import torch
import torch.nn as nn
import torch.nn.functional as F

y_true = torch.tensor([
    [3.0],
    [5.0],
    [2.0]
])

y_pred = torch.tensor([
    [2.0],
    [5.0],
    [4.0]
])

# Mean Squared Error (MSE)
criterion = nn.MSELoss()

loss = criterion(y_pred, y_true)

print("MSE:", loss.item())

# Mean Absolute Error (MAE)
criterion = nn.L1Loss()

loss = criterion(y_pred, y_true)

print("MAE:", loss.item())

# Binary Cross Entropy (BCE)
# Raw logits
logits = torch.tensor([
    [2.0],
    [-1.0],
    [1.5],
    [0.8]
])

y_true = torch.tensor([
    [1.0],
    [0.0],
    [1.0],
    [1.0]
])

criterion = nn.BCEWithLogitsLoss()

loss = criterion(logits, y_true)

print("BCE With Logits:", loss.item())

# Categorical Cross Entropy (CCE)
# Raw logits from model
logits = torch.tensor([
    [2.0, 1.0, 0.1],
    [0.5, 2.0, 1.0],
    [0.1, 0.2, 2.0]
])

# Target class indices
targets = torch.tensor([
    0,
    1,
    2
])

criterion = nn.CrossEntropyLoss()

loss = criterion(logits, targets)

print("Cross Entropy:", loss.item())