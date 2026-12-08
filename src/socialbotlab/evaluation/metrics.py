
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader


def evaluate_predictions(y_true, y_pred, bot_scores) -> dict:
    """
    Calculate binary classification metrics.

    Label convention:
        0 = human
        1 = bot

    bot_scores must contain the probability of class 1.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    bot_scores = np.asarray(bot_scores, dtype=np.float64)

    if (
        y_true.ndim != 1
        or y_pred.ndim != 1
        or bot_scores.ndim != 1
    ):
        raise ValueError("Inputs must be one-dimensional.")

    if not (
        len(y_true) == len(y_pred) == len(bot_scores)
    ):
        raise ValueError("Input lengths must match.")

    if len(y_true) == 0:
        raise ValueError("Evaluation inputs must not be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("True labels must be 0 or 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Predicted labels must be 0 or 1.")

    if (
        not np.isfinite(bot_scores).all()
        or (bot_scores < 0).any()
        or (bot_scores > 1).any()
    ):
        raise ValueError("Bot scores must be probabilities in [0, 1].")

    if 1 not in y_true:
        raise ValueError("Evaluation requires positive Bot examples.")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "bot_f1": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "bot_ap": float(
            average_precision_score(y_true, bot_scores)
        ),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "samples": int(len(y_true)),
    }


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Evaluate a two-class PyTorch model on a DataLoader.

    Returns:
        Classification metrics and confusion matrix counts.
    """
    model.eval()

    all_true = []
    all_pred = []
    all_scores = []

    with torch.inference_mode():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)

            logits = model(batch_x)

            if logits.ndim != 2 or logits.shape[1] != 2:
                raise ValueError(
                    "Model output must have shape (batch_size, 2)."
                )

            probs = torch.softmax(logits, dim=1)

            bot_scores = probs[:, 1]
            pred_labels = torch.argmax(logits, dim=1)

            all_true.extend(batch_y.cpu().tolist())
            all_pred.extend(pred_labels.cpu().tolist())
            all_scores.extend(bot_scores.cpu().tolist())

    return evaluate_predictions(
        all_true,
        all_pred,
        all_scores,
    )
