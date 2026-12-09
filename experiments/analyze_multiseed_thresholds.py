
"""Analyze threshold robustness across paired MLP seeds."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from experiments.sweep_thresholds import (
    predict_checkpoint_scores,
)
from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.evaluation.thresholds import sweep_thresholds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

FPR_BUDGETS = {
    "fpr_le_1pct": 0.01,
    "fpr_le_5pct": 0.05,
    "fpr_le_10pct": 0.10,
    "fpr_le_20pct": 0.20,
}

SUMMARY_METRICS = (
    "threshold",
    "bot_precision",
    "bot_recall",
    "bot_f1",
    "bot_ap",
    "false_positive_rate",
)


def select_best_f1(rows: list[dict]) -> dict:
    """Select maximum Bot F1, breaking ties by lower FPR."""

    if not rows:
        raise ValueError("Threshold results are empty.")

    return max(
        rows,
        key=lambda r: (
            r["bot_f1"],
            -r["false_positive_rate"],
            r["threshold"],
        ),
    )


def select_under_fpr(
    rows: list[dict],
    budget: float,
) -> dict:
    """Select maximum recall within a fixed FPR budget."""

    if not 0 <= budget <= 1:
        raise ValueError("FPR budget must be in [0, 1].")

    feasible = [
        r for r in rows
        if r["false_positive_rate"] <= budget
    ]

    if not feasible:
        raise ValueError(
            f"No feasible threshold for FPR <= {budget}"
        )

    return max(
        feasible,
        key=lambda r: (
            r["bot_recall"],
            r["bot_precision"],
            -r["false_positive_rate"],
            r["threshold"],
        ),
    )


def summarize_selected_points(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """Compute mean, sample SD and paired seed differences."""

    if details.duplicated(
        ["seed", "variant", "selection"]
    ).any():
        raise ValueError("Duplicate seed/variant/selection rows.")

    summaries = []

    for selection, subset in details.groupby("selection"):
        baseline = (
            subset.loc[subset["variant"] == "baseline"]
            .set_index("seed")
            .sort_index()
        )

        weighted = (
            subset.loc[subset["variant"] == "weighted"]
            .set_index("seed")
            .sort_index()
        )

        if (
            len(baseline) < 2
            or not baseline.index.equals(weighted.index)
        ):
            raise ValueError(
                f"Missing or insufficient paired seeds: {selection}"
            )

        for metric in SUMMARY_METRICS:
            base_values = baseline[metric]
            weighted_values = weighted[metric]
            differences = weighted_values - base_values

            for variant, values in (
                ("baseline", base_values),
                ("weighted", weighted_values),
                ("weighted_minus_baseline", differences),
            ):
                summaries.append({
                    "selection": selection,
                    "metric": metric,
                    "variant": variant,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                })

    return pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze multi-seed MLP thresholds."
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
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 101, 202, 303, 404],
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide at least two unique seeds.")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    _, val_df = load_train_val_splits(args.data_path)

    y_true = (
        (val_df["label"] == "bot")
        .astype("int64")
        .to_numpy()
    )

    thresholds = [i / 100 for i in range(1, 100)]

    grid_records = []
    selected_records = []

    for seed in args.seeds:
        for variant in ("baseline", "weighted"):
            checkpoint = (
                args.results_dir
                / f"mlp_{variant}_seed{seed}.pt"
            )

            print(
                f"Evaluating {variant}, seed={seed}",
                flush=True,
            )

            scores = predict_checkpoint_scores(
                val_df=val_df,
                checkpoint_path=checkpoint,
                device=device,
            )

            rows = sweep_thresholds(
                y_true=y_true,
                bot_scores=scores,
                thresholds=thresholds,
            )

            grid_records.extend(
                {
                    "seed": seed,
                    "variant": variant,
                    **row,
                }
                for row in rows
            )

            selected = {
                "best_f1": select_best_f1(rows),
            }

            for name, budget in FPR_BUDGETS.items():
                selected[name] = select_under_fpr(
                    rows, budget
                )

            for selection, point in selected.items():
                selected_records.append({
                    "seed": seed,
                    "variant": variant,
                    "selection": selection,
                    **point,
                })

            best = selected["best_f1"]

            print(
                f"  Best F1={best['bot_f1']:.6f}, "
                f"threshold={best['threshold']:.2f}, "
                f"AP={best['bot_ap']:.6f}"
            )

    args.results_dir.mkdir(
        parents=True, exist_ok=True
    )

    grid = pd.DataFrame(grid_records)
    details = pd.DataFrame(selected_records)
    summary = summarize_selected_points(details)

    grid_path = (
        args.results_dir
        / "mlp_multiseed_threshold_grid.csv"
    )
    detail_path = (
        args.results_dir
        / "mlp_multiseed_threshold_details.csv"
    )
    summary_path = (
        args.results_dir
        / "mlp_multiseed_threshold_summary.csv"
    )

    grid.to_csv(grid_path, index=False)
    details.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nBest-F1 threshold comparison:\n")

    best_summary = summary.loc[
        (summary["selection"] == "best_f1")
        & (summary["metric"].isin([
            "bot_f1",
            "bot_recall",
            "bot_ap",
            "threshold",
        ]))
    ]

    for _, row in best_summary.iterrows():
        print(
            f"{row['metric']:<16}"
            f"{row['variant']:<26}"
            f"{row['mean']:.6f} +/- {row['std']:.6f}"
        )

    print(f"\nGrid: {grid_path}")
    print(f"Details: {detail_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
