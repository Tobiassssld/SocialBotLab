import torch
from torch import nn


class BotMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(5, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":

    model = BotMLP()

    dummy_x = torch.randn(256, 5)
    dummy_y = torch.randint(0, 2, (256,), dtype=torch.long)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    weights_before = model.fc1.weight.detach().clone()

    # Forward Pass
    output = model(dummy_x)
    loss = criterion(output, dummy_y)

    # Backward Pass
    optimizer.zero_grad()
    loss.backward()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    optimizer.step()

    with torch.no_grad():
        updated_output = model(dummy_x)
        updated_loss = criterion(updated_output, dummy_y)

    print("Loss before:", loss.item())
    print("Loss after:", updated_loss.item())


    weights_after = model.fc1.weight.detach().clone()

    print("Weights changed:", not torch.equal(weights_before, weights_after))