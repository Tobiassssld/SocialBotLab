
"""Summarize paired multi-seed MLP experiments."""

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

METRICS = (
    "bot_f1",
    "macro_f1",
    "bot_ap",
    "bot_precision",
    "bot_recall",
    "false_positive_rate",
)

CONTROLLED_CONFIG = (
    "epochs",
    "batch_size",
    "learning_rate",
    "hidden_dim",
    "device",
    "loss",
)


def load_runs(
    results_dir: Path,
    seeds: list[int],
) -> pd.DataFrame:
    """Load experiment results and validate paired settings."""

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique, nonempty seeds.")

    records = []
    reference_signature = None

    for seed in seeds:
        for variant in ("baseline", "weighted"):
            path = (
                results_dir
                / f"mlp_{variant}_seed{seed}.json"
            )

            with path.open("r", encoding="utf-8") as file:
                result = json.load(file)

            config = result["config"]
            validation = result["validation"]

            expected_weighting = (
                None if variant == "baseline"
                else "balanced"
            )

            if config["seed"] != seed:
                raise ValueError(f"Seed mismatch: {path}")

            if config["class_weighting"] != expected_weighting:
                raise ValueError(
                    f"Class weighting mismatch: {path}"
                )

            signature = (
                tuple(
                    config[key] for key in CONTROLLED_CONFIG
                ),
                tuple(result["features"]),
                tuple(sorted(result["dataset"].items())),
            )

            if reference_signature is None:
                reference_signature = signature
            elif signature != reference_signature:
                raise ValueError(
                    f"Experimental conditions differ: {path}"
                )

            tp = validation["tp"]
            fp = validation["fp"]
            fn = validation["fn"]
            tn = validation["tn"]

            if tp + fp + fn + tn != validation["samples"]:
                raise ValueError(
                    f"Confusion matrix mismatch: {path}"
                )

            records.append({
                "seed": seed,
                "variant": variant,
                "bot_f1": validation["bot_f1"],
                "macro_f1": validation["macro_f1"],
                "bot_ap": validation["bot_ap"],
                "bot_precision": (
                    tp / (tp + fp) if tp + fp else 0.0
                ),
                "bot_recall": (
                    tp / (tp + fn) if tp + fn else 0.0
                ),
                "false_positive_rate": (
                    fp / (fp + tn) if fp + tn else 0.0
                ),
            })

    return pd.DataFrame(records)


def summarize_runs(
    details: pd.DataFrame,
) -> pd.DataFrame:
    """Compute sample SD and paired weighted-minus-baseline deltas."""

    records = []

    for metric in METRICS:
        for variant in ("baseline", "weighted"):
            values = details.loc[
                details["variant"] == variant, metric
            ]

            records.append({
                "metric": metric,
                "variant": variant,
                "mean": values.mean(),
                "std": values.std(ddof=1),
            })

        paired = details.pivot(
            index="seed",
            columns="variant",
            values=metric,
        )

        differences = (
            paired["weighted"] - paired["baseline"]
        )

        records.append({
            "metric": metric,
            "variant": "weighted_minus_baseline",
            "mean": differences.mean(),
            "std": differences.std(ddof=1),
        })

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize multi-seed MLP experiments."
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

    args = parser.parse_args()

    details = load_runs(
        results_dir=args.results_dir,
        seeds=args.seeds,
    )

    summary = summarize_runs(details)

    detail_path = (
        args.results_dir / "mlp_multiseed_details.csv"
    )
    summary_path = (
        args.results_dir / "mlp_multiseed_summary.csv"
    )

    details.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nMulti-seed results (mean +/- sample SD)\n")

    for _, row in summary.iterrows():
        print(
            f"{row['metric']:<22}"
            f"{row['variant']:<26}"
            f"{row['mean']:.6f} +/- {row['std']:.6f}"
        )

    print(f"\nDetails saved to: {detail_path}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
