
"""Compare decision thresholds for saved MLP checkpoints."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    add_ratio_feature,
)
from socialbotlab.evaluation.thresholds import sweep_thresholds
from socialbotlab.models.mlp import BotMLP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def predict_checkpoint_scores(
    val_df,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Restore a checkpoint and predict validation Bot scores."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    feature_columns = checkpoint["feature_columns"]

    if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or len(feature_columns) != len(set(feature_columns))
            or any(
        feature not in PROFILE_FEATURE_COLUMNS
        for feature in feature_columns
    )
            or checkpoint["model_config"]["input_dim"] != len(feature_columns)
    ):
        raise ValueError("Invalid checkpoint feature schema.")

    # Reconstruct the original preprocessing from
    # the training-fitted scaler statistics.
    features = add_ratio_feature(val_df)

    raw_features = features[
        feature_columns
    ].to_numpy(dtype=np.float64)

    if (
        not np.isfinite(raw_features).all()
        or (raw_features < 0).any()
    ):
        raise ValueError("Invalid validation features.")

    mean = np.asarray(
        checkpoint["scaler_mean"],
        dtype=np.float64,
    )
    scale = np.asarray(
        checkpoint["scaler_scale"],
        dtype=np.float64,
    )

    if (
        mean.shape != (len(feature_columns),)
        or scale.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid checkpoint scaler statistics.")

    x = np.log1p(raw_features)
    x = ((x - mean) / scale).astype(np.float32)

    model = BotMLP(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    scores = []

    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(
                x[start:start + batch_size]
            ).to(device)

            logits = model(batch)

            batch_scores = torch.softmax(
                logits, dim=1
            )[:, 1]

            scores.append(
                batch_scores.cpu().numpy()
            )

    return np.concatenate(scores)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep MLP decision thresholds."
    )

    parser.add_argument(
        "--data-path",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "processed"
            / "profile_features_labeled.csv"
        ),
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=RESULTS_DIR / "mlp_baseline_seed42.pt",
    )
    parser.add_argument(
        "--weighted-checkpoint",
        type=Path,
        default=RESULTS_DIR / "mlp_weighted_seed42.pt",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=RESULTS_DIR / "mlp_threshold_sweep_seed42.csv",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    # Official test data is excluded by this loader.
    _, val_df = load_train_val_splits(args.data_path)

    y_true = (
        (val_df["label"] == "bot")
        .astype("int64")
        .to_numpy()
    )

    # Include low thresholds, which are particularly
    # important for the original unweighted model.
    thresholds = [i / 100 for i in range(1, 100)]

    all_rows = []

    for model_name, checkpoint_path in [
        ("baseline", args.baseline_checkpoint),
        ("weighted", args.weighted_checkpoint),
    ]:
        print(f"\nEvaluating {model_name}...")

        bot_scores = predict_checkpoint_scores(
            val_df=val_df,
            checkpoint_path=checkpoint_path,
            device=device,
        )

        rows = sweep_thresholds(
            y_true,
            bot_scores,
            thresholds,
        )

        for row in rows:
            all_rows.append({
                "model": model_name,
                **row,
            })

        at_half = next(
            row for row in rows
            if row["threshold"] == 0.5
        )

        best = max(
            rows,
            key=lambda row: row["bot_f1"],
        )

        print(
            "At threshold 0.50: "
            f"F1={at_half['bot_f1']:.6f}, "
            f"Recall={at_half['bot_recall']:.6f}, "
            f"Precision={at_half['bot_precision']:.6f}"
        )

        print(
            "Best validation F1: "
            f"threshold={best['threshold']:.2f}, "
            f"F1={best['bot_f1']:.6f}, "
            f"Recall={best['bot_recall']:.6f}, "
            f"Precision={best['bot_precision']:.6f}, "
            f"FP={best['fp']}"
        )

        print(f"Average Precision: {best['bot_ap']:.6f}")

    args.output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved to: {args.output_path}")


if __name__ == "__main__":
    main()
