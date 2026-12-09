import pytest
import json
import math

import pandas as pd

from experiments.train_mlp import run_experiment

from socialbotlab.data.extraction import extract_profiles
from socialbotlab.data.merging import build_labeled_dataset
from socialbotlab.data.dataset import (
    load_train_val_splits,
    build_data_loaders,
)


@pytest.mark.parametrize(
    "class_weighting, expected_weights",
    [
        ("none", None),
        ("balanced", [0.75, 1.5]),
    ],
)
def test_mlp_experiment_end_to_end(
    tmp_path,
    class_weighting,
    expected_weights,
):
    """Run the full pipeline on a tiny synthetic dataset."""

    df = pd.DataFrame({
        "id": [
            "u1", "u2", "u3", "u4",
            "u5", "u6", "u7", "u8",
        ],
        "split": [
            "train", "train", "train", "train",
            "train", "train", "val", "val",
        ],
        "label": [
            "human", "bot", "human", "bot",
            "human", "human", "human", "bot",
        ],
        "followers_count": [
            10, 100, 20, 200, 30, 300, 40, 400,
        ],
        "following_count": [
            5, 50, 8, 80, 10, 100, 12, 120,
        ],
        "tweet_count": [
            2, 20, 3, 30, 4, 40, 5, 50,
        ],
        "listed_count": [
            0, 1, 0, 2, 1, 3, 0, 2,
        ],
    })

    data_path = tmp_path / "profiles.csv"
    output_path = tmp_path / "results" / "test_mlp.json"

    df.to_csv(data_path, index=False)

    results = run_experiment(
        data_path=data_path,
        output_path=output_path,
        epochs=1,
        batch_size=2,
        seed=42,
        device_name="cpu",
        class_weighting=class_weighting,
    )

    assert output_path.is_file()
    assert output_path.with_suffix(".pt").is_file()

    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert saved["dataset"]["train_samples"] == 6
    assert saved["dataset"]["validation_samples"] == 2

    assert len(saved["training"]["loss_per_epoch"]) == 1
    assert math.isfinite(saved["training"]["loss_per_epoch"][0])

    assert saved["validation"]["samples"] == 2
    assert results["validation"] == saved["validation"]

    assert saved["config"]["class_weights"] == (
        pytest.approx(expected_weights)
        if expected_weights is not None
        else None
    )


def test_raw_data_to_dataloader(tmp_path):
    """Test the complete data pipeline using synthetic users."""

    users = [
        {
            "id": f"u{i}",
            "public_metrics": {
                "followers_count": i * 10,
                "following_count": i * 5,
                "tweet_count": i * 3,
                "listed_count": i,
            },
        }
        for i in range(1, 7)
    ]

    user_path = tmp_path / "user.json"
    feature_path = tmp_path / "features.csv"
    label_path = tmp_path / "labels.csv"
    split_path = tmp_path / "splits.csv"
    output_path = tmp_path / "labeled.csv"

    user_path.write_text(
        json.dumps(users),
        encoding="utf-8",
    )

    pd.DataFrame({
        "id": [f"u{i}" for i in range(1, 7)],
        "label": [
            "human", "bot", "human",
            "bot", "human", "bot",
        ],
    }).to_csv(label_path, index=False)

    pd.DataFrame({
        "id": [f"u{i}" for i in range(1, 7)],
        "split": [
            "train", "train", "train",
            "valid", "valid", "test",
        ],
    }).to_csv(split_path, index=False)

    count = extract_profiles(user_path, feature_path)
    assert count == 6

    summary = build_labeled_dataset(
        feature_path,
        label_path,
        split_path,
        output_path,
    )

    assert summary == {
        "rows": 6,
        "train": 3,
        "val": 2,
        "test": 1,
    }

    train_df, val_df = load_train_val_splits(output_path)

    train_loader, val_loader, scaler = build_data_loaders(
        train_df,
        val_df,
        batch_size=2,
        seed=42,
    )

    train_x, train_y = train_loader.dataset.tensors
    val_x, val_y = val_loader.dataset.tensors

    assert train_x.shape == (3, 5)
    assert val_x.shape == (2, 5)

    assert train_y.tolist() == [0, 1, 0]
    assert val_y.tolist() == [1, 0]

    assert len(scaler.mean_) == 5