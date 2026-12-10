
"""Compare baseline and weighted MLP experiments."""

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

CONTROLLED_PARAMETERS = (
    "epochs",
    "batch_size",
    "learning_rate",
    "seed",
    "hidden_dim",
    "device",
)


def load_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def summarize(result: dict) -> dict:
    metrics = result["validation"]

    tp = metrics["tp"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tn = metrics["tn"]

    total = tp + fp + fn + tn

    if total != metrics["samples"]:
        raise ValueError("Confusion matrix sample count mismatch.")

    return {
        "bot_precision": tp / (tp + fp) if tp + fp else 0.0,
        "bot_recall": tp / (tp + fn) if tp + fn else 0.0,
        "bot_f1": metrics["bot_f1"],
        "macro_f1": metrics["macro_f1"],
        "bot_ap": metrics["bot_ap"],
        "accuracy": (tp + tn) / total,
        "false_positive_rate": (
            fp / (fp + tn) if fp + tn else 0.0
        ),
        "predicted_bot_rate": (tp + fp) / total,
    }


def compare_results(
    baseline: dict,
    weighted: dict,
) -> list[dict]:
    for parameter in CONTROLLED_PARAMETERS:
        if (
            baseline["config"][parameter]
            != weighted["config"][parameter]
        ):
            raise ValueError(
                f"Experiment configuration differs: {parameter}"
            )

    if baseline["dataset"] != weighted["dataset"]:
        raise ValueError("Dataset metadata differs.")

    if baseline["features"] != weighted["features"]:
        raise ValueError("Feature definitions differ.")

    base_metrics = summarize(baseline)
    weighted_metrics = summarize(weighted)

    return [
        {
            "metric": metric,
            "baseline": base_value,
            "weighted": weighted_metrics[metric],
            "difference": weighted_metrics[metric] - base_value,
        }
        for metric, base_value in base_metrics.items()
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Compare MLP baseline and weighted experiments."
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        default=RESULTS_DIR / "mlp_baseline_seed42.json",
    )
    parser.add_argument(
        "--weighted",
        type=Path,
        default=RESULTS_DIR / "mlp_weighted_seed42.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "mlp_comparison_seed42.csv",
    )

    args = parser.parse_args()

    baseline = load_result(args.baseline)
    weighted = load_result(args.weighted)

    rows = compare_results(baseline, weighted)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "metric",
                "baseline",
                "weighted",
                "difference",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"{'Metric':<24}"
        f"{'Baseline':>12}"
        f"{'Weighted':>12}"
        f"{'Difference':>14}"
    )

    for row in rows:
        print(
            f"{row['metric']:<24}"
            f"{row['baseline']:>12.6f}"
            f"{row['weighted']:>12.6f}"
            f"{row['difference']:>+14.6f}"
        )

    print(f"\nComparison saved to: {args.output}")


if __name__ == "__main__":
    main()
