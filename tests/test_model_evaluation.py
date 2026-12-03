import pandas as pd
import pytest

from src.model_evaluation import evaluate_predictions


def test_evaluate_predictions():
    y_true = pd.Series(["bot", "bot", "human", "human"])

    y_pred = ["bot", "human", "bot", "human"]

    bot_scores = [0.9, 0.4, 0.6, 0.1]

    metrics = evaluate_predictions(
        y_true,
        y_pred,
        bot_scores
    )

    assert metrics["bot_f1"] == pytest.approx(0.5)
    assert metrics["macro_f1"] == pytest.approx(0.5)
    assert metrics["bot_ap"] == pytest.approx(5/6)