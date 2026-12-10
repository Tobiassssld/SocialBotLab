
"""Compare traditional ML baselines with the existing MLP."""

import time
from pathlib import Path

import joblib
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from experiments.analyze_multiseed_thresholds import (
    select_best_f1,
    select_under_fpr,
)
from experiments.sweep_thresholds import predict_checkpoint_scores

from socialbotlab.data.dataset import load_train_val_splits
from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    prepare_scaled_features,
)
from socialbotlab.evaluation.thresholds import sweep_thresholds


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "profile_features_labeled.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "baselines"

MLP_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "ablation"
    / "baseline_seed42.pt"
)

SEED = 42
THRESHOLDS = [i / 100 for i in range(1, 100)]


def evaluate_scores(name, y_true, scores):
    """Apply the same evaluation protocol to every model."""

    rows = sweep_thresholds(
        y_true=y_true,
        bot_scores=scores,
        thresholds=THRESHOLDS,
    )

    best = select_best_f1(rows)
    low_fpr = select_under_fpr(rows, budget=0.05)

    default = next(
        row for row in rows
        if row["threshold"] == 0.5
    )

    result = {
        "model": name,
        "bot_ap": best["bot_ap"],
        "f1_at_05": default["bot_f1"],
        "best_f1": best["bot_f1"],
        "best_f1_threshold": best["threshold"],
        "fpr5_recall": low_fpr["bot_recall"],
        "fpr5_actual_fpr": low_fpr["false_positive_rate"],
        "fpr5_threshold": low_fpr["threshold"],
    }

    print(
        f"{name:<20} "
        f"AP={result['bot_ap']:.6f} "
        f"BestF1={result['best_f1']:.6f} "
        f"Recall@FPR5%={result['fpr5_recall']:.6f}"
    )

    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load official train and validation splits only.
    train_df, val_df = load_train_val_splits(DATA_PATH)

    # Identical feature schema and train-fitted preprocessing.
    X_train, X_val, scaler = prepare_scaled_features(
        train_df=train_df,
        val_df=val_df,
        selected_features=PROFILE_FEATURE_COLUMNS,
    )

    y_train = (
        (train_df["label"] == "bot")
        .astype("int64")
        .to_numpy()
    )

    y_val = (
        (val_df["label"] == "bot")
        .astype("int64")
        .to_numpy()
    )

    print("Train shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Feature count:", len(PROFILE_FEATURE_COLUMNS))
    print()

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=SEED,
            class_weight=None,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=20,
            random_state=SEED,
            class_weight=None,
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        print(f"Training {name}...", flush=True)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        # Explicitly locate the positive Bot class.
        bot_index = list(model.classes_).index(1)

        scores = model.predict_proba(X_val)[:, bot_index]

        result = evaluate_scores(
            name=name,
            y_true=y_val,
            scores=scores,
        )

        result["training_seconds"] = elapsed
        results.append(result)

        # Save model and its fitted preprocessing together.
        artifact = {
            "model": model,
            "scaler": scaler,
            "feature_columns": PROFILE_FEATURE_COLUMNS.copy(),
            "seed": SEED,
        }

        artifact_path = (
            OUTPUT_DIR / f"{name.lower()}_seed{SEED}.joblib"
        )

        joblib.dump(artifact, artifact_path)

        print(
            f"Training time: {elapsed:.2f} seconds"
        )
        print(f"Saved model: {artifact_path}")
        print()

    # Evaluate the previously trained five-feature MLP.
    print("Evaluating existing BotMLP...", flush=True)

    if not MLP_CHECKPOINT.is_file():
        raise FileNotFoundError(MLP_CHECKPOINT)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    mlp_scores = predict_checkpoint_scores(
        val_df=val_df,
        checkpoint_path=MLP_CHECKPOINT,
        device=device,
    )

    mlp_result = evaluate_scores(
        name="BotMLP",
        y_true=y_val,
        scores=mlp_scores,
    )

    mlp_result["training_seconds"] = None
    results.append(mlp_result)

    # Build the comparison table.
    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "bot_ap",
        ascending=False,
    )

    output_path = (
        OUTPUT_DIR / "model_comparison_seed42.csv"
    )

    comparison.to_csv(output_path, index=False)

    print("\n=== Model Comparison ===")
    print(comparison.round(6).to_string(index=False))
    print(f"\nSaved comparison: {output_path}")


if __name__ == "__main__":
    main()
