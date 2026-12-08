
import pandas as pd
import pytest

from experiments.verify_dataset import verify_datasets


@pytest.fixture
def reference_csv(tmp_path):
    df = pd.DataFrame({
        "id": ["001", "002", "003"],
        "followers_count": [10, 20, 30],
        "following_count": [5, 6, 7],
        "tweet_count": [1, 2, 3],
        "listed_count": [0, 1, 2],
        "label": ["human", "bot", "human"],
        "split": ["train", "val", "test"],
    })

    path = tmp_path / "reference.csv"
    df.to_csv(path, index=False)

    return path


def test_identical_data_different_row_order(
    reference_csv, tmp_path
):
    df = pd.read_csv(
        reference_csv,
        dtype={"id": "string"},
    )

    candidate = df.iloc[::-1].copy()
    candidate["split"] = candidate["split"].replace({
        "val": "valid",
    })

    candidate_path = tmp_path / "candidate.csv"
    candidate.to_csv(candidate_path, index=False)

    verify_datasets(reference_csv, candidate_path)


def test_feature_mismatch_detected(
    reference_csv, tmp_path
):
    df = pd.read_csv(
        reference_csv,
        dtype={"id": "string"},
    )

    df.loc[
        df["id"] == "002", "followers_count"
    ] = 9999

    candidate_path = tmp_path / "candidate.csv"
    df.to_csv(candidate_path, index=False)

    with pytest.raises(AssertionError):
        verify_datasets(reference_csv, candidate_path)