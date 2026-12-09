
import pytest
import torch

from torch.utils.data import DataLoader, TensorDataset
from socialbotlab.evaluation.thresholds import sweep_thresholds

from socialbotlab.models.mlp import BotMLP
from socialbotlab.evaluation.metrics import (
    evaluate_model,
    evaluate_predictions,
)


def test_known_classification_metrics():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]
    bot_scores = [0.9, 0.4, 0.6, 0.1]

    metrics = evaluate_predictions(
        y_true,
        y_pred,
        bot_scores,
    )

    assert metrics["bot_f1"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["bot_ap"] == pytest.approx(5 / 6)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 1
    assert metrics["samples"] == 4


def test_evaluate_model_with_synthetic_data():
    torch.manual_seed(42)

    features = torch.randn(6, 5)
    labels = torch.tensor(
        [0, 1, 0, 1, 0, 1],
        dtype=torch.long,
    )

    dataset = TensorDataset(features, labels)
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = BotMLP()

    metrics = evaluate_model(
        model=model,
        val_loader=loader,
        device=torch.device("cpu"),
    )

    assert metrics["samples"] == 6

    assert (
        metrics["tp"]
        + metrics["fp"]
        + metrics["fn"]
        + metrics["tn"]
    ) == 6

    assert 0.0 <= metrics["bot_f1"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["bot_ap"] <= 1.0


def test_mismatched_input_lengths():
    with pytest.raises(ValueError, match="lengths"):
        evaluate_predictions(
            y_true=[0, 1],
            y_pred=[0],
            bot_scores=[0.1, 0.9],
        )



def test_threshold_sweep_metrics():
    y_true = [0, 0, 1, 1]
    bot_scores = [0.1, 0.6, 0.4, 0.9]

    results = sweep_thresholds(
        y_true,
        bot_scores,
        thresholds=[0.5, 0.7],
    )

    default = results[0]
    higher = results[1]

    assert default["tp"] == 1
    assert default["fp"] == 1
    assert default["fn"] == 1
    assert default["tn"] == 1
    assert default["bot_f1"] == pytest.approx(0.5)

    assert higher["tp"] == 1
    assert higher["fp"] == 0
    assert higher["bot_f1"] == pytest.approx(2 / 3)

    # AP stays constant when only the threshold changes.
    assert default["bot_ap"] == higher["bot_ap"]


def test_threshold_sweep_rejects_invalid_scores():
    with pytest.raises(ValueError, match="Bot scores"):
        sweep_thresholds(
            y_true=[0, 1],
            bot_scores=[0.2, float("nan")],
            thresholds=[0.5],
        )
