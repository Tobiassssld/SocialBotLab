
import pandas as pd
import pytest
import torch

from socialbotlab.data.dataset import (
    load_train_val_splits,
    build_data_loaders,
)

from socialbotlab.models.mlp import BotMLP


@pytest.fixture
def sample_csv(tmp_path):
    df = pd.DataFrame({
        "id": ["001", "002", "003", "004", "005", "006"],
        "split": ["train", "train", "train", "val", "val", "test"],
        "label": ["human", "bot", "human", "bot", "human", "bot"],
        "followers_count": [10, 20, 30, 40, 50, 60],
        "following_count": [5, 8, 7, 9, 10, 11],
        "tweet_count": [3, 7, 20, 2, 5, 30],
        "listed_count": [0, 1, 2, 0, 1, 2],
    })

    path = tmp_path / "profiles.csv"
    df.to_csv(path, index=False)

    return path


def test_official_splits(sample_csv):
    train_df, val_df = load_train_val_splits(sample_csv)

    assert len(train_df) == 3
    assert len(val_df) == 2

    assert train_df["id"].iloc[0] == "001"
    assert "006" not in train_df["id"].tolist()
    assert "006" not in val_df["id"].tolist()


def test_dataloader_shapes_and_labels(sample_csv):
    train_df, val_df = load_train_val_splits(sample_csv)

    train_loader, val_loader, scaler = build_data_loaders(
        train_df,
        val_df,
        batch_size=2,
        seed=42,
    )

    X_train, y_train = train_loader.dataset.tensors
    X_val, y_val = val_loader.dataset.tensors

    assert X_train.shape == (3, 5)
    assert X_val.shape == (2, 5)

    assert X_train.dtype == torch.float32
    assert y_train.dtype == torch.int64

    assert y_train.tolist() == [0, 1, 0]
    assert y_val.tolist() == [1, 0]

    assert len(scaler.mean_) == 5


def test_invalid_labels(sample_csv):
    df = pd.read_csv(sample_csv, dtype={"id": "string"})
    df.loc[df["id"] == "002", "label"] = "unknown"
    df.to_csv(sample_csv, index=False)

    with pytest.raises(ValueError, match="Invalid labels"):
        load_train_val_splits(sample_csv)


def test_ablation_dataloader_shapes(sample_csv):

    train_df, val_df = load_train_val_splits(sample_csv)


    selected_features = [
        "followers_count",
        "following_count",
        "listed_count",
        "following_follower_ratio",
    ]


    train_loader, val_loader, scaler = build_data_loaders(
        train_df,
        val_df,
        batch_size=256,
        seed=42,
        selected_features=selected_features,
    )


    X_batch, y_batch = next(iter(train_loader))


    assert X_batch.ndim == 2
    assert X_batch.shape[1] == len(selected_features)
    assert X_batch.shape[0] == y_batch.shape[0]

    assert len(scaler.mean_) == 4

    model = BotMLP(
        input_dim=len(selected_features),
        hidden_dim=16,
        num_classes=2,
    )

    logits = model(X_batch)

    assert logits.shape == (X_batch.shape[0], 2)