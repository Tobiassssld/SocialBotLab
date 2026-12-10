
"""Analyze threshold robustness across feature ablation models."""

from pathlib import Path

import pandas as pd
import torch

from experiments.analyze_multiseed_thresholds import (
    FPR_BUDGETS,
    select_best_f1,
    select_under_fpr,
)
from experiments.run_ablation import get_filename
from experiments.sweep_thresholds import predict_checkpoint_scores

from socialbotlab.data.ablation import generate_ablation_configs
from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.data.preprocessing import PROFILE_FEATURE_COLUMNS
from socialbotlab.evaluation.thresholds import sweep_thresholds


SEEDS = [42, 101, 202, 303, 404]

DATA_PATH = Path("data/processed/profile_features_labeled.csv")
RESULTS_DIR = Path("results/ablation")

THRESHOLDS = [i / 100 for i in range(1, 100)]


def summarize_details(details: pd.DataFrame) -> pd.DataFrame:
    """Summarize metrics and paired differences against baseline."""

    if details.duplicated(
        ["seed", "variant", "selection"]
    ).any():
        raise ValueError("Duplicate experiment results.")

    records = []

    for (variant, selection), group in details.groupby(
        ["variant", "selection"],
        sort=True,
    ):
        group = group.set_index("seed").sort_index()

        baseline = details.loc[
            (details["variant"] == "baseline")
            & (details["selection"] == selection)
        ].set_index("seed").sort_index()

        if (
            len(group) < 2
            or not group.index.equals(baseline.index)
        ):
            raise ValueError(
                f"Missing paired seeds: {variant}, {selection}"
            )

        record = {
            "variant": variant,
            "selection": selection,
        }

        for metric in (
            "bot_f1",
            "bot_recall",
            "bot_ap",
            "false_positive_rate",
            "threshold",
        ):
            values = group[metric]
            differences = values - baseline[metric]

            record[f"{metric}_mean"] = values.mean()
            record[f"{metric}_std"] = values.std(ddof=1)
            record[f"{metric}_delta_mean"] = differences.mean()
            record[f"{metric}_delta_std"] = differences.std(ddof=1)

        records.append(record)

    return pd.DataFrame(records)


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    # Validation only: official test split remains untouched.
    _, val_df = load_train_val_splits(DATA_PATH)

    y_true = (
        (val_df["label"] == "bot")
        .astype("int64")
        .to_numpy()
    )

    configs = generate_ablation_configs(PROFILE_FEATURE_COLUMNS)

    detail_records = []

    for seed in SEEDS:
        for config in configs:
            excluded = config["excluded_feature"]
            variant = excluded or "baseline"

            filename = get_filename(excluded, seed)
            checkpoint_path = (
                RESULTS_DIR / filename
            ).with_suffix(".pt")

            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)

            print(
                f"Evaluating seed={seed}, variant={variant}",
                flush=True,
            )

            # Restore the model and obtain Bot probabilities.
            scores = predict_checkpoint_scores(
                val_df=val_df,
                checkpoint_path=checkpoint_path,
                device=device,
            )

            # Evaluate all 99 thresholds.
            rows = sweep_thresholds(
                y_true=y_true,
                bot_scores=scores,
                thresholds=THRESHOLDS,
            )

            selected = {
                "best_f1": select_best_f1(rows),
            }

            for name, budget in FPR_BUDGETS.items():
                selected[name] = select_under_fpr(
                    rows,
                    budget=budget,
                )

            for selection, point in selected.items():
                detail_records.append({
                    "seed": seed,
                    "variant": variant,
                    "selection": selection,
                    **point,
                })

            best = selected["best_f1"]

            print(
                f"  AP={best['bot_ap']:.6f}, "
                f"Best F1={best['bot_f1']:.6f}, "
                f"Threshold={best['threshold']:.2f}"
            )

    details = pd.DataFrame(detail_records)
    summary = summarize_details(details)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    details_path = (
        RESULTS_DIR / "ablation_threshold_details.csv"
    )
    summary_path = (
        RESULTS_DIR / "ablation_threshold_summary.csv"
    )

    details.to_csv(details_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n=== Best Validation F1 ===")

    best_rows = summary.loc[
        summary["selection"] == "best_f1"
    ]

    for _, row in best_rows.iterrows():
        print(
            f"{row['variant']:<26} "
            f"F1={row['bot_f1_mean']:.6f} "
            f"+/- {row['bot_f1_std']:.6f} "
            f"Delta={row['bot_f1_delta_mean']:+.6f} "
            f"Threshold={row['threshold_mean']:.3f}"
        )

    print("\n=== Recall at FPR <= 5% ===")

    fpr_rows = summary.loc[
        summary["selection"] == "fpr_le_5pct"
    ]

    for _, row in fpr_rows.iterrows():
        print(
            f"{row['variant']:<26} "
            f"Recall={row['bot_recall_mean']:.6f} "
            f"Delta={row['bot_recall_delta_mean']:+.6f} "
            f"FPR={row['false_positive_rate_mean']:.6f}"
        )

    print(f"\nDetails saved to: {details_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
