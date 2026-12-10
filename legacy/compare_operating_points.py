
"""Compare model recall under fixed false-positive budgets."""

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def select_operating_point(
    model_df: pd.DataFrame,
    max_fpr: float,
):
    """Select the highest-recall threshold under an FPR budget."""

    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must be between 0 and 1.")

    feasible = model_df.loc[
        model_df["false_positive_rate"] <= max_fpr
    ].copy()

    if feasible.empty:
        return None

    feasible = feasible.sort_values(
        by=[
            "bot_recall",
            "bot_precision",
            "false_positive_rate",
        ],
        ascending=[False, False, True],
    )

    return feasible.iloc[0]


def main():
    parser = argparse.ArgumentParser(
        description="Compare recall at fixed FPR budgets."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=(
            PROJECT_ROOT
            / "results"
            / "mlp_threshold_sweep_seed42.csv"
        ),
    )

    args = parser.parse_args()
    df = pd.read_csv(args.input)

    budgets = [0.01, 0.05, 0.10, 0.20]

    for budget in budgets:
        print(f"\nMaximum FPR: {budget:.0%}")

        for model in ["baseline", "weighted"]:
            model_df = df.loc[
                df["model"] == model
            ]

            result = select_operating_point(
                model_df,
                max_fpr=budget,
            )

            if result is None:
                print(
                    f"  {model}: no feasible threshold "
                    "in the current grid"
                )
                continue

            print(
                f"  {model:<10} "
                f"threshold={result['threshold']:.2f} "
                f"recall={result['bot_recall']:.4f} "
                f"precision={result['bot_precision']:.4f} "
                f"F1={result['bot_f1']:.4f} "
                f"FPR={result['false_positive_rate']:.4f}"
            )


if __name__ == "__main__":
    main()
