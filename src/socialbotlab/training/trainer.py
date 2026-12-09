
"""Training utilities for classification models."""

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Train the model for one epoch.

    Returns the correctly normalized epoch loss.
    """

    model.train()

    total_loss = 0.0
    total_normalizer = 0.0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        if (
            isinstance(criterion, nn.CrossEntropyLoss)
            and criterion.weight is not None
        ):
            normalizer = float(
                criterion.weight[batch_y].sum().item()
            )
        else:
            normalizer = float(batch_y.numel())

        total_loss += loss.item() * normalizer
        total_normalizer += normalizer

    if total_normalizer == 0:
        raise ValueError("Training DataLoader is empty.")

    return total_loss / total_normalizer
