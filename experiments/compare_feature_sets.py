
"""Compare five-feature and drop-tweet model variants."""

import time
from pathlib import Path

import joblib
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from experiments.compare_baselines import evaluate_scores
from experiments.sweep_thresholds import predict_checkpoint_scores

from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    prepare_scaled_features,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/processed/profile_features_labeled.csv"
OUTPUT_DIR = ROOT / "results/baselines"

SELECTED_FEATURES = [
    feature for feature in PROFILE_FEATURE_COLUMNS
    if feature != "tweet_count"
]


def main():
    train_df, val_df = load_train_val_splits(DATA_PATH)

    X_train, X_val, scaler = prepare_scaled_features(
        train_df,
        val_df,
        selected_features=SELECTED_FEATURES,
    )

    y_train = (train_df["label"] == "bot").astype(int).to_numpy()
    y_val = (val_df["label"] == "bot").astype(int).to_numpy()

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight=None,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=20,
            random_state=42,
            class_weight=None,
            n_jobs=-1,
        ),
    }

    records = []

    for name, model in models.items():
        print(f"\nTraining {name} without tweet_count...")

        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start

        bot_index = list(model.classes_).index(1)
        scores = model.predict_proba(X_val)[:, bot_index]

        result = evaluate_scores(name, y_val, scores)
        result["training_seconds"] = elapsed
        result["feature_set"] = "drop_tweet"
        records.append(result)

        joblib.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_columns": SELECTED_FEATURES.copy(),
                "seed": 42,
            },
            OUTPUT_DIR / f"{name.lower()}_drop_tweet_seed42.joblib",
        )

    print("\nEvaluating four-feature BotMLP...")

    checkpoint = (
        ROOT / "results/ablation/drop_tweet_count_seed42.pt"
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    scores = predict_checkpoint_scores(
        val_df,
        checkpoint,
        device,
    )

    result = evaluate_scores("BotMLP", y_val, scores)
    result["training_seconds"] = None
    result["feature_set"] = "drop_tweet"
    records.append(result)

    # Reuse the existing five-feature comparison.
    baseline = pd.read_csv(
        OUTPUT_DIR / "model_comparison_seed42.csv"
    )
    baseline["feature_set"] = "all_5"

    comparison = pd.concat(
        [baseline, pd.DataFrame(records)],
        ignore_index=True,
    )

    output = OUTPUT_DIR / "feature_set_comparison_seed42.csv"
    comparison.to_csv(output, index=False)

    print("\n=== Cross-Model Feature Ablation ===")

    columns = [
        "model",
        "feature_set",
        "bot_ap",
        "best_f1",
        "fpr5_recall",
    ]

    print(
        comparison[columns]
        .sort_values(["model", "feature_set"])
        .round(6)
        .to_string(index=False)
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":
    main()
