
from pathlib import Path

import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset

from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    prepare_scaled_features,
)


def load_train_val_splits(csv_path: str | Path):
    """
    Load labeled user profiles and return official train/val splits.

    The official test split is excluded from training and validation.
    """
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"id": "string"})

    required_columns = {
        "id",
        "label",
        "split",
        *PROFILE_FEATURE_COLUMNS[:-1],
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["id"].isna().any() or df["id"].duplicated().any():
        raise ValueError("Dataset contains missing or duplicate IDs.")

    train_df = df.loc[df["split"] == "train"].copy()
    val_df = df.loc[df["split"] == "val"].copy()

    if train_df.empty or val_df.empty:
        raise ValueError("Both train and validation splits are required.")

    for name, split_df in [
        ("train", train_df),
        ("val", val_df),
    ]:
        if not split_df["label"].isin(["bot", "human"]).all():
            raise ValueError(f"Invalid labels in {name} split.")

    return train_df, val_df


def encode_labels(df: pd.DataFrame) -> torch.Tensor:
    """Encode human=0 and bot=1 as int64 class labels."""
    if not df["label"].isin(["bot", "human"]).all():
        raise ValueError("Labels must be 'bot' or 'human'.")

    encoded = (
        (df["label"] == "bot")
        .astype("int64")
        .to_numpy(copy=True)
    )

    return torch.from_numpy(encoded)


def build_data_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    batch_size: int = 256,
    seed: int = 42,
    selected_features: list[str] | None = None,
):
    """
    Prepare features and build reproducible PyTorch DataLoaders.

    Returns:
        train_loader, val_loader, fitted_scaler
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    X_train, X_val, scaler = prepare_scaled_features(
        train_df,
        val_df,
        selected_features = selected_features
    )

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        encode_labels(train_df),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        encode_labels(val_df),
    )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )



    return train_loader, val_loader, scaler
