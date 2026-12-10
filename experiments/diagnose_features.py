
"""Diagnose profile feature distributions and correlations."""

from pathlib import Path

import numpy as np
import pandas as pd

from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    add_ratio_feature,
)


DATA_PATH = Path("data/processed/profile_features_labeled.csv")
OUTPUT_DIR = Path("results/diagnostics")


def analyze_distribution(df, split_name, label):
    """Describe feature distributions within one class."""

    subset = df.loc[df["label"] == label]
    records = []

    for feature in PROFILE_FEATURE_COLUMNS:
        values = subset[feature].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid values in {feature}")

        records.append({
            "split": split_name,
            "label": label,
            "feature": feature,
            "samples": len(values),
            "zero_rate": float(np.mean(values == 0)),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.90)),
            "p99": float(np.quantile(values, 0.99)),
            "log1p_mean": float(np.log1p(values).mean()),
        })

    return records


def analyze_correlations(df, split_name, label):
    """Compute class-conditional Spearman correlations."""

    subset = df.loc[df["label"] == label]

    correlations = subset[
        PROFILE_FEATURE_COLUMNS
    ].corr(method="spearman")

    records = []

    for feature in PROFILE_FEATURE_COLUMNS:
        if feature == "tweet_count":
            continue

        records.append({
            "split": split_name,
            "label": label,
            "feature": feature,
            "spearman_with_tweet_count": correlations.loc[
                "tweet_count", feature
            ],
        })

    return records


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_train_val_splits(DATA_PATH)

    distributions = []
    correlations = []

    for split_name, df in [
        ("train", train_df),
        ("val", val_df),
    ]:
        df = add_ratio_feature(df)

        bot_rate = (df["label"] == "bot").mean()

        print(
            f"{split_name}: "
            f"{len(df):,} samples, "
            f"Bot rate={bot_rate:.2%}"
        )

        for label in ["human", "bot"]:
            distributions.extend(
                analyze_distribution(df, split_name, label)
            )
            correlations.extend(
                analyze_correlations(df, split_name, label)
            )

    distribution_df = pd.DataFrame(distributions)
    correlation_df = pd.DataFrame(correlations)

    distribution_df.to_csv(
        OUTPUT_DIR / "feature_distributions.csv",
        index=False,
    )

    correlation_df.to_csv(
        OUTPUT_DIR / "tweet_correlations.csv",
        index=False,
    )

    print("\n=== Tweet Count Distribution ===")

    tweet_rows = distribution_df.loc[
        distribution_df["feature"] == "tweet_count",
        [
            "split",
            "label",
            "samples",
            "zero_rate",
            "median",
            "p90",
            "p99",
        ],
    ]

    print(tweet_rows.to_string(index=False))

    print("\n=== Tweet Count Spearman Correlations ===")

    print(
        correlation_df.round(4).to_string(index=False)
    )

    print("\nSaved diagnostic CSV files to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
