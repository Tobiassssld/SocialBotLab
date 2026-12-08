
"""CLI for streaming TwiBot-22 profile feature extraction."""

import argparse
from pathlib import Path

from socialbotlab.data.extraction import extract_profiles


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Extract TwiBot-22 user profile features."
    )

    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "twibot22" / "user.json",
    )

    parser.add_argument(
        "--output-path",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "processed"
            / "profile_features_full.csv"
        ),
    )

    args = parser.parse_args()

    count = extract_profiles(
        input_path=args.input_path,
        output_path=args.output_path,
    )

    print(f"Extracted {count:,} users")
    print(f"Saved to: {args.output_path}")


if __name__ == "__main__":
    main()
