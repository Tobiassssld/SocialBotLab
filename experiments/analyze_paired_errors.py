
"""Compare paired prediction errors by tweet-count group."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.sweep_thresholds import predict_checkpoint_scores
from socialbotlab.data.dataset import load_train_val_splits


DATA_PATH = Path("data/processed/profile_features_labeled.csv")
RESULTS_DIR = Path("results/ablation")
OUTPUT_DIR = Path("results/diagnostics")

SEED = 42
SELECTION = "fpr_le_5pct"


def get_threshold(details, variant):
    matched = details.loc[
        (details["seed"] == SEED)
        & (details["variant"] == variant)
        & (details["selection"] == SELECTION)
    ]

    if len(matched) != 1:
        raise ValueError(
            f"Expected exactly one threshold for {variant}"
        )

    return float(matched.iloc[0]["threshold"])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _, val_df = load_train_val_splits(DATA_PATH)

    threshold_details = pd.read_csv(
        RESULTS_DIR / "ablation_threshold_details.csv"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoints = {
        "baseline": RESULTS_DIR / f"baseline_seed{SEED}.pt",
        "tweet_count": (
            RESULTS_DIR / f"drop_tweet_count_seed{SEED}.pt"
        ),
    }

    predictions = {}

    for variant, checkpoint_path in checkpoints.items():
        threshold = get_threshold(
            threshold_details, variant
        )

        scores = predict_checkpoint_scores(
            val_df=val_df,
            checkpoint_path=checkpoint_path,
            device=device,
        )

        if len(scores) != len(val_df):
            raise ValueError("Prediction count mismatch")

        predictions[variant] = scores > threshold

        print(
            f"{variant}: threshold={threshold:.2f}"
        )

    # Predictions are aligned to the same validation rows.
    comparison = pd.DataFrame({
        "label": val_df["label"].to_numpy(),
        "tweet_count": val_df["tweet_count"].to_numpy(),
        "baseline_positive": predictions["baseline"],
        "drop_positive": predictions["tweet_count"],
    })

    comparison["baseline_only"] = (
        comparison["baseline_positive"]
        & ~comparison["drop_positive"]
    )

    comparison["drop_only"] = (
        comparison["drop_positive"]
        & ~comparison["baseline_positive"]
    )

    comparison["both_positive"] = (
        comparison["baseline_positive"]
        & comparison["drop_positive"]
    )

    print("\n=== Overall Paired Predictions ===")

    for label in ["bot", "human"]:
        subset = comparison.loc[
            comparison["label"] == label
        ]

        print(
            f"{label:<6} "
            f"N={len(subset):>7} "
            f"BaselinePos={subset['baseline_positive'].sum():>7} "
            f"DropPos={subset['drop_positive'].sum():>7} "
            f"Both={subset['both_positive'].sum():>7} "
            f"BaseOnly={subset['baseline_only'].sum():>7} "
            f"DropOnly={subset['drop_only'].sum():>7}"
        )

    # Group users by their raw tweet counts.
    bins = [-np.inf, 0, 10, 100, 1000, 10000, np.inf]

    labels = [
        "0",
        "1-10",
        "11-100",
        "101-1000",
        "1001-10000",
        ">10000",
    ]

    comparison["tweet_bin"] = pd.cut(
        comparison["tweet_count"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    records = []

    for (label, tweet_bin), group in comparison.groupby(
        ["label", "tweet_bin"],
        observed=True,
    ):
        n = len(group)

        baseline_rate = group["baseline_positive"].mean()
        drop_rate = group["drop_positive"].mean()

        records.append({
            "label": label,
            "tweet_bin": str(tweet_bin),
            "samples": n,
            "baseline_positive_rate": baseline_rate,
            "drop_positive_rate": drop_rate,
            "delta_positive_rate": drop_rate - baseline_rate,
            "baseline_only": int(group["baseline_only"].sum()),
            "drop_only": int(group["drop_only"].sum()),
        })

    result = pd.DataFrame(records)

    result_path = (
        OUTPUT_DIR / "paired_errors_by_tweet_count.csv"
    )

    result.to_csv(result_path, index=False)

    print("\n=== Error Analysis by Tweet Count ===")

    print(
        result.round(4).to_string(index=False)
    )

    print(f"\nSaved to: {result_path}")


if __name__ == "__main__":
    main()
