
"""Verify that two dataset CSVs contain identical records."""

import argparse
from pathlib import Path

import pandas as pd


COLUMNS = [
    "id",
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count",
    "label",
    "split",
]


def load_normalized_dataset(path: Path) -> pd.DataFrame:
    """Load and normalize a labeled dataset for comparison."""

    df = pd.read_csv(
        path,
        dtype={
            "id": "string",
            "label": "string",
            "split": "string",
        },
    )

    if set(df.columns) != set(COLUMNS):
        raise ValueError(f"Unexpected columns in {path}")

    if df["id"].isna().any() or df["id"].duplicated().any():
        raise ValueError(f"Missing or duplicate IDs in {path}")

    # Normalize equivalent validation split names.
    df["split"] = df["split"].replace({"valid": "val"})

    return (
        df[COLUMNS]
        .sort_values("id")
        .reset_index(drop=True)
    )


def verify_datasets(reference: Path, candidate: Path) -> None:
    original = load_normalized_dataset(reference)
    rebuilt = load_normalized_dataset(candidate)

    print(f"Reference rows: {len(original):,}")
    print(f"Candidate rows: {len(rebuilt):,}")

    pd.testing.assert_frame_equal(
        original,
        rebuilt,
        check_dtype=False,
        check_exact=True,
    )

    print("PASS: User IDs match.")
    print("PASS: Labels and splits match.")
    print("PASS: Profile feature values match.")
    print("PASS: No missing or extra records.")
    print("\nDATASET CONSISTENCY VERIFIED")


def main():
    parser = argparse.ArgumentParser(
        description="Compare two labeled profile datasets."
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)

    args = parser.parse_args()
    verify_datasets(args.reference, args.candidate)


if __name__ == "__main__":
    main()
