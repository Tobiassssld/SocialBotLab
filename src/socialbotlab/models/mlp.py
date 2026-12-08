
from torch import nn


class BotMLP(nn.Module):
    """Multi-layer perceptron for binary social bot detection."""

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 16,
        num_classes: int = 2,
    ):
        super().__init__()

        if min(input_dim, hidden_dim, num_classes) <= 0:
            raise ValueError("Layer dimensions must be positive.")

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
