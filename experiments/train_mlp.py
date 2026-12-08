
"""Train and evaluate the MLP social bot detection baseline."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from socialbotlab.data.dataset import (
    build_data_loaders,
    load_train_val_splits,
)
from socialbotlab.data.preprocessing import PROFILE_FEATURE_COLUMNS
from socialbotlab.evaluation.metrics import evaluate_model
from socialbotlab.models.mlp import BotMLP
from socialbotlab.training.trainer import train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "profile_features_labeled.csv"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT / "results" / "mlp_baseline_seed42.json"
)


def run_experiment(
    data_path: str | Path,
    output_path: str | Path,
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 0.001,
    seed: int = 42,
    hidden_dim: int = 16,
    device_name: str = "auto",
) -> dict:
    """Run the MLP baseline and save metrics and model artifacts."""

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    # Reproducible random initialization.
    torch.manual_seed(seed)

    if device_name == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    # Load official splits and prepare features.
    train_df, val_df = load_train_val_splits(data_path)

    train_loader, val_loader, scaler = build_data_loaders(
        train_df=train_df,
        val_df=val_df,
        batch_size=batch_size,
        seed=seed,
    )

    # Build model.
    model = BotMLP(
        input_dim=len(PROFILE_FEATURE_COLUMNS),
        hidden_dim=hidden_dim,
        num_classes=2,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # Training.
    loss_history = []

    for epoch in range(epochs):
        average_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        loss_history.append(float(average_loss))

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    # Validation.
    metrics = evaluate_model(
        model=model,
        val_loader=val_loader,
        device=device,
    )

    results = {
        "experiment": "mlp_baseline",
        "model": "BotMLP",
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "hidden_dim": hidden_dim,
            "device": str(device),
            "loss": "CrossEntropyLoss",
            "class_weighting": None,
        },
        "features": list(PROFILE_FEATURE_COLUMNS),
        "dataset": {
            "train_samples": len(train_df),
            "validation_samples": len(val_df),
            "train_bots": int(
                (train_df["label"] == "bot").sum()
            ),
            "validation_bots": int(
                (val_df["label"] == "bot").sum()
            ),
        },
        "training": {
            "loss_per_epoch": loss_history,
        },
        "validation": metrics,
    }

    # Save metrics.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # Save model and preprocessing state.
    checkpoint_path = output_path.with_suffix(".pt")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "input_dim": len(PROFILE_FEATURE_COLUMNS),
                "hidden_dim": hidden_dim,
                "num_classes": 2,
            },
            "feature_columns": list(PROFILE_FEATURE_COLUMNS),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
        checkpoint_path,
    )

    print("Validation metrics:", metrics)
    print("Results saved to:", output_path)
    print("Model saved to:", checkpoint_path)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train the SocialBotLab MLP baseline."
    )

    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    run_experiment(
        data_path=args.data_path,
        output_path=args.output_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
