
"""Evaluate binary classification across decision thresholds."""

import numpy as np
from sklearn.metrics import average_precision_score


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def sweep_thresholds(
    y_true,
    bot_scores,
    thresholds,
) -> list[dict]:
    """
    Evaluate Bot predictions at multiple thresholds.

    Label convention:
        0 = human
        1 = bot

    A score must be strictly greater than the threshold
    to predict Bot. At 0.5, this matches argmax behavior
    for a two-class softmax, including exact ties.
    """

    y_true = np.asarray(y_true)
    bot_scores = np.asarray(
        bot_scores, dtype=np.float64
    )
    thresholds = np.asarray(
        list(thresholds), dtype=np.float64
    )

    if (
        y_true.ndim != 1
        or bot_scores.ndim != 1
        or thresholds.ndim != 1
    ):
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0 or len(y_true) != len(bot_scores):
        raise ValueError("Invalid input lengths.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1.")

    if not np.isin(y_true, [0, 1]).all() or len(np.unique(y_true)) != 2:
        raise ValueError("Both classes are required.")

    if (
        not np.isfinite(bot_scores).all()
        or ((bot_scores < 0) | (bot_scores > 1)).any()
    ):
        raise ValueError("Bot scores must be in [0, 1].")

    if (
        len(thresholds) == 0
        or not np.isfinite(thresholds).all()
        or ((thresholds <= 0) | (thresholds >= 1)).any()
    ):
        raise ValueError("Thresholds must be between 0 and 1.")

    bot_mask = y_true == 1
    human_mask = y_true == 0
    total = len(y_true)

    # AP is independent of the chosen classification threshold.
    ap = float(average_precision_score(y_true, bot_scores))

    results = []

    for threshold in thresholds:
        predicted_bot = bot_scores > threshold

        tp = int(np.count_nonzero(predicted_bot & bot_mask))
        fp = int(np.count_nonzero(predicted_bot & human_mask))
        fn = int(np.count_nonzero(~predicted_bot & bot_mask))
        tn = int(np.count_nonzero(~predicted_bot & human_mask))

        bot_f1 = safe_divide(
            2 * tp,
            2 * tp + fp + fn,
        )

        human_f1 = safe_divide(
            2 * tn,
            2 * tn + fp + fn,
        )

        results.append({
            "threshold": float(threshold),
            "bot_precision": safe_divide(tp, tp + fp),
            "bot_recall": safe_divide(tp, tp + fn),
            "bot_f1": bot_f1,
            "macro_f1": (bot_f1 + human_f1) / 2,
            "bot_ap": ap,
            "accuracy": (tp + tn) / total,
            "false_positive_rate": safe_divide(
                fp, fp + tn
            ),
            "predicted_bot_rate": (tp + fp) / total,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    return results
