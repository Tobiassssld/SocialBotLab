
"""Class weighting utilities for imbalanced classification."""

import pandas as pd
import torch


def compute_balanced_class_weights(
    train_labels: pd.Series,
) -> torch.Tensor:
    """
    Compute balanced class weights using training labels only.

    Class convention:
        0 = human
        1 = bot

    Formula:
        weight[c] = n_samples / (n_classes * count[c])

    Returns:
        Float32 tensor with shape (2,), ordered [human, bot].
    """
    if train_labels.empty:
        raise ValueError("Training labels must not be empty.")

    if not train_labels.isin(["human", "bot"]).all():
        raise ValueError("Training labels must be human or bot.")

    counts = train_labels.value_counts()

    if "human" not in counts or "bot" not in counts:
        raise ValueError(
            "Training labels must contain both classes."
        )

    n_samples = len(train_labels)
    n_classes = 2

    human_weight = n_samples / (
        n_classes * counts["human"]
    )

    bot_weight = n_samples / (
        n_classes * counts["bot"]
    )

    return torch.tensor(
        [human_weight, bot_weight],
        dtype=torch.float32,
    )
