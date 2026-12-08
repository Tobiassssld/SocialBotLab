
import pandas as pd
import pytest

from socialbotlab.data.merging import (
    build_labeled_dataset,
    merge_profile_labels,
)


@pytest.fixture
def sample_tables():
    profiles = pd.DataFrame({
        "id": ["001", "002", "003", "004", "999"],
        "followers_count": [10, 20, 30, 40, 50],
        "following_count": [5, 6, 7, 8, 9],
        "tweet_count": [1, 2, 3, 4, 5],
        "listed_count": [0, 0, 1, 1, 2],
    })

    labels = pd.DataFrame({
        "id": ["001", "002", "003", "004"],
        "label": ["human", "bot", "human", "bot"],
    })

    splits = pd.DataFrame({
        "id": ["001", "002", "003", "004"],
        "split": ["train", "train", "valid", "test"],
    })

    return profiles, labels, splits


def test_merge_normalizes_split_and_excludes_unlabeled(sample_tables):
    profiles, labels, splits = sample_tables

    result = merge_profile_labels(
        profiles, labels, splits
    )

    assert len(result) == 4
    assert "999" not in result["id"].tolist()
    assert result["split"].tolist() == [
        "train", "train", "val", "test"
    ]


def test_build_dataset_csv_end_to_end(sample_tables, tmp_path):
    profiles, labels, splits = sample_tables

    feature_path = tmp_path / "features.csv"
    label_path = tmp_path / "labels.csv"
    split_path = tmp_path / "splits.csv"
    output_path = tmp_path / "output" / "labeled.csv"

    profiles.to_csv(feature_path, index=False)
    labels.to_csv(label_path, index=False)
    splits.to_csv(split_path, index=False)

    summary = build_labeled_dataset(
        feature_path,
        label_path,
        split_path,
        output_path,
    )

    saved = pd.read_csv(
        output_path, dtype={"id": "string"}
    )

    assert output_path.is_file()
    assert summary == {
        "rows": 4,
        "train": 2,
        "val": 1,
        "test": 1,
    }
    assert saved["id"].iloc[0] == "001"


def test_duplicate_ids_rejected(sample_tables):
    profiles, labels, splits = sample_tables

    labels = pd.concat(
        [labels, labels.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate"):
        merge_profile_labels(
            profiles, labels, splits
        )


def test_missing_labeled_user_rejected(sample_tables):
    profiles, labels, splits = sample_tables

    profiles = profiles[
        profiles["id"] != "002"
    ].copy()

    with pytest.raises(ValueError, match="missing"):
        merge_profile_labels(
            profiles, labels, splits
        )


def test_invalid_split_rejected(sample_tables):
    profiles, labels, splits = sample_tables

    splits.loc[
        splits["id"] == "003", "split"
    ] = "unknown"

    with pytest.raises(ValueError, match="Invalid split"):
        merge_profile_labels(
            profiles, labels, splits
        )
