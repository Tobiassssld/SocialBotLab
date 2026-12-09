
import math

import pytest
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from socialbotlab.models.mlp import BotMLP
from socialbotlab.training.trainer import train_one_epoch


def test_mlp_output_shape():
    model = BotMLP()

    x = torch.randn(4, 5)
    logits = model(x)

    assert logits.shape == (4, 2)


def test_train_one_epoch_updates_parameters():
    torch.manual_seed(42)

    features = torch.randn(8, 5)
    labels = torch.tensor(
        [0, 1, 0, 1, 0, 1, 0, 1],
        dtype=torch.long,
    )

    dataset = TensorDataset(features, labels)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    model = BotMLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    weights_before = model.fc1.weight.detach().clone()

    average_loss = train_one_epoch(
        model=model,
        train_loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    weights_after = model.fc1.weight.detach().clone()

    assert math.isfinite(average_loss)
    assert average_loss > 0
    assert not torch.equal(weights_before, weights_after)


def test_invalid_model_dimensions():
    with pytest.raises(ValueError, match="positive"):
        BotMLP(input_dim=0)


def test_weighted_training_loss_normalization():
    torch.manual_seed(7)

    features = torch.randn(4, 5)
    labels = torch.tensor([0, 0, 0, 1])

    weights = torch.tensor([1.0, 3.0])

    model = BotMLP()

    with torch.no_grad():
        logits = model(features)

        individual_losses = (
            -torch.log_softmax(logits, dim=1)[
                torch.arange(len(labels)),
                labels,
            ]
        )

        expected_loss = (
            individual_losses * weights[labels]
        ).sum() / weights[labels].sum()

    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=2,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    # Zero learning rate allows exact comparison with
    # the fixed model predictions above.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.0,
    )

    actual_loss = train_one_epoch(
        model=model,
        train_loader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    assert actual_loss == pytest.approx(
        expected_loss.item(),
        rel=1e-6,
    )
