
import pandas as pd
import pytest
import torch

from socialbotlab.training.class_weights import (
    compute_balanced_class_weights,
)


def test_balanced_class_weights():
    labels = pd.Series(
        ["human"] * 6 + ["bot"] * 2
    )

    weights = compute_balanced_class_weights(labels)

    expected = torch.tensor(
        [8 / (2 * 6), 8 / (2 * 2)],
        dtype=torch.float32,
    )

    torch.testing.assert_close(weights, expected)

    assert weights.shape == (2,)
    assert weights[1] > weights[0]


def test_single_class_rejected():
    labels = pd.Series(["human", "human", "human"])

    with pytest.raises(ValueError, match="both classes"):
        compute_balanced_class_weights(labels)


def test_invalid_labels_rejected():
    labels = pd.Series(["human", "bot", "unknown"])

    with pytest.raises(ValueError, match="human or bot"):
        compute_balanced_class_weights(labels)
