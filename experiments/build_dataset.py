
"""Build the labeled TwiBot-22 profile dataset."""

import argparse
from pathlib import Path

from socialbotlab.data.merging import build_labeled_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"


def main():
    parser = argparse.ArgumentParser(
        description="Build the labeled SocialBotLab dataset."
    )

    parser.add_argument(
        "--features",
        type=Path,
        default=DATA_ROOT / "processed" / "profile_features_full.csv",
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=DATA_ROOT / "twibot22" / "label.csv",
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=DATA_ROOT / "twibot22" / "split.csv",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            DATA_ROOT
            / "processed"
            / "profile_features_labeled.csv"
        ),
    )

    args = parser.parse_args()

    summary = build_labeled_dataset(
        feature_path=args.features,
        label_path=args.labels,
        split_path=args.splits,
        output_path=args.output,
    )

    print("Dataset successfully built")
    print(f"Total labeled users: {summary['rows']:,}")
    print(f"Train: {summary['train']:,}")
    print(f"Validation: {summary['val']:,}")
    print(f"Test: {summary['test']:,}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
