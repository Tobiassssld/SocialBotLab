
"""Build a labeled profile dataset from TwiBot-22 files."""

import os
import tempfile
from pathlib import Path

import pandas as pd

from socialbotlab.data.preprocessing import PROFILE_FEATURE_COLUMNS


BASE_FEATURE_COLUMNS = PROFILE_FEATURE_COLUMNS[:-1]


def _validate_table(
    df: pd.DataFrame,
    required_columns: set[str],
    name: str,
) -> pd.DataFrame:
    """Validate schema and unique, non-empty user IDs."""

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )

    result = df.copy()
    result["id"] = result["id"].astype("string")

    if (
        result["id"].isna().any()
        or result["id"].str.strip().eq("").any()
    ):
        raise ValueError(f"{name}: missing or empty user IDs")

    if result["id"].duplicated().any():
        raise ValueError(f"{name}: duplicate user IDs")

    return result


def merge_profile_labels(
    profile_df: pd.DataFrame,
    label_df: pd.DataFrame,
    split_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge extracted profile features with official labels and splits.

    Only labeled users are included. Every labeled user must have
    a matching feature record and an official split assignment.
    """

    profiles = _validate_table(
        profile_df,
        {"id", *BASE_FEATURE_COLUMNS},
        "profiles",
    )

    labels = _validate_table(
        label_df,
        {"id", "label"},
        "labels",
    )

    splits = _validate_table(
        split_df,
        {"id", "split"},
        "splits",
    )

    if not labels["label"].isin(["human", "bot"]).all():
        raise ValueError("Invalid labels found")

    # Normalize the official 'valid' naming to 'val'.
    splits["split"] = splits["split"].replace({
        "valid": "val",
    })

    if not splits["split"].isin(
        ["train", "val", "test"]
    ).all():
        raise ValueError("Invalid split values found")

    labeled_ids = set(labels["id"])

    missing_profiles = labeled_ids - set(profiles["id"])
    missing_splits = labeled_ids - set(splits["id"])

    if missing_profiles:
        raise ValueError(
            f"{len(missing_profiles)} labeled users "
            "are missing from profile features"
        )

    if missing_splits:
        raise ValueError(
            f"{len(missing_splits)} labeled users "
            "are missing split assignments"
        )

    merged = (
        profiles[["id", *BASE_FEATURE_COLUMNS]]
        .merge(
            labels[["id", "label"]],
            on="id",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            splits[["id", "split"]],
            on="id",
            how="inner",
            validate="one_to_one",
        )
    )

    if len(merged) != len(labels):
        raise ValueError(
            "Merge did not preserve all labeled users"
        )

    if not merged["split"].eq("train").any():
        raise ValueError("Training split is empty")

    if not merged["split"].eq("val").any():
        raise ValueError("Validation split is empty")

    return merged


def build_labeled_dataset(
    feature_path: str | Path,
    label_path: str | Path,
    split_path: str | Path,
    output_path: str | Path,
) -> dict:
    """
    Read source CSVs, validate and merge them, and write the result.

    Returns a summary of dataset partition sizes.
    """

    profiles = pd.read_csv(
        feature_path, dtype={"id": "string"}
    )
    labels = pd.read_csv(
        label_path, dtype={"id": "string"}
    )
    splits = pd.read_csv(
        split_path, dtype={"id": "string"}
    )

    merged = merge_profile_labels(
        profiles,
        labels,
        splits,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Write atomically to protect an existing valid output.
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            merged.to_csv(file, index=False)

        os.replace(temporary_path, output_path)

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return {
        "rows": int(len(merged)),
        "train": int(merged["split"].eq("train").sum()),
        "val": int(merged["split"].eq("val").sum()),
        "test": int(merged["split"].eq("test").sum()),
    }
