import torch
import torch.nn as nn


class SimpleNeuralNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        # Hidden layer: 2 inputs -> 2 neurons
        self.hidden = nn.Linear(2, 2)

        # Output layer: 2 inputs -> 1 neuron
        self.output = nn.Linear(2, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # Hidden layer
        x = self.hidden(x)
        x = self.relu(x)

        # Output layer
        x = self.output(x)
        x = self.sigmoid(x)

        return x


# Create model
model = SimpleNeuralNetwork()

# Input data
X = torch.tensor([
    [1.0, 2.0],
    [0.0, 1.0],
    [2.0, 1.0]
])

# Forward propagation
predictions = model(X)

print(predictions)