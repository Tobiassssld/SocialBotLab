"""
Usage from repository root:
    python -m experiments.final_test --freeze
    python -m experiments.final_test --evaluate
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from experiments.sweep_thresholds import predict_checkpoint_scores
from socialbotlab.data.preprocessing import PROFILE_FEATURE_COLUMNS, add_ratio_feature
from socialbotlab.evaluation.metrics import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
DATA_REL = "data/processed/profile_features_labeled.csv"
OUTPUT_DIR = ROOT / "results" / "final"
MANIFEST_PATH = OUTPUT_DIR / "frozen_protocol.json"
TEST_RESULTS_PATH = OUTPUT_DIR / "official_test_results.csv"

FULL_FEATURES = list(PROFILE_FEATURE_COLUMNS)
DROP_TWEET_FEATURES = [x for x in FULL_FEATURES if x != "tweet_count"]

# These candidates were selected using validation results before opening test labels.
CANDIDATES = [
    {
        "name": "BotMLP_drop_tweet",
        "kind": "mlp",
        "path": "results/ablation/drop_tweet_count_seed42.pt",
        "features": DROP_TWEET_FEATURES,
    },
    {
        "name": "LogisticRegression_all5",
        "kind": "sklearn",
        "path": "results/baselines/logisticregression_seed42.joblib",
        "features": FULL_FEATURES,
    },
    {
        "name": "RandomForest_all5",
        "kind": "sklearn",
        "path": "results/baselines/randomforest_seed42.joblib",
        "features": FULL_FEATURES,
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def one_row(df: pd.DataFrame, **filters) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for key, value in filters.items():
        mask &= df[key] == value
    selected = df.loc[mask]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one validation row for {filters}, got {len(selected)}")
    return selected.iloc[0]


def validation_thresholds(name: str, mlp_detail: pd.DataFrame, comparison: pd.DataFrame) -> dict:
    if name == "BotMLP_drop_tweet":
        best = one_row(mlp_detail, seed=42, variant="tweet_count", selection="best_f1")
        fpr5 = one_row(mlp_detail, seed=42, variant="tweet_count", selection="fpr_le_5pct")
        thresholds = {
            "best_f1": float(best["threshold"]),
            "fpr_le_5pct": float(fpr5["threshold"]),
        }
    else:
        original_name = name.rsplit("_all5", 1)[0]
        row = one_row(comparison, model=original_name)
        thresholds = {
            "best_f1": float(row["best_f1_threshold"]),
            "fpr_le_5pct": float(row["fpr5_threshold"]),
        }
    if any(not (0 < t < 1) for t in thresholds.values()):
        raise ValueError(f"Invalid frozen validation threshold for {name}: {thresholds}")
    return thresholds


def check_artifact_metadata(candidate: dict) -> None:
    artifact_path = ROOT / candidate["path"]
    expected_features = candidate["features"]
    if candidate["kind"] == "mlp":
        checkpoint = torch.load(artifact_path, map_location="cpu", weights_only=True)
        if (
            checkpoint["feature_columns"] != expected_features
            or checkpoint["model_config"]["input_dim"] != len(expected_features)
        ):
            raise ValueError(f"MLP checkpoint schema mismatch: {artifact_path}")
    else:
        # Only load locally trained, trusted joblib files.
        saved = joblib.load(artifact_path)
        if (
            saved["feature_columns"] != expected_features
            or saved["scaler"].n_features_in_ != len(expected_features)
            or list(saved["model"].classes_) != [0, 1]
        ):
            raise ValueError(f"sklearn artifact schema mismatch: {artifact_path}")


def freeze() -> None:
    if MANIFEST_PATH.exists():
        raise FileExistsError(f"Protocol already frozen. Keep it unchanged: {MANIFEST_PATH}")
    if TEST_RESULTS_PATH.exists():
        raise FileExistsError(f"Official test already evaluated: {TEST_RESULTS_PATH}")

    data_path = ROOT / DATA_REL
    mlp_details_path = ROOT / "results/ablation/ablation_threshold_details.csv"
    comparison_path = ROOT / "results/baselines/model_comparison_seed42.csv"

    for path in (data_path, mlp_details_path, comparison_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    # Load validation result CSVs only; no test rows or labels are inspected here.
    mlp_detail = pd.read_csv(mlp_details_path)
    comparison = pd.read_csv(comparison_path)

    frozen_candidates = []
    for candidate in CANDIDATES:
        artifact_path = ROOT / candidate["path"]
        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)
        check_artifact_metadata(candidate)
        thresholds = validation_thresholds(candidate["name"], mlp_detail, comparison)
        frozen_candidates.append({
            **candidate,
            "sha256": sha256_file(artifact_path),
            "thresholds": thresholds,
        })

    manifest = {
        "protocol_version": 1,
        "selection_basis": "validation_only",
        "primary_metric": "bot_ap",
        "secondary_metrics": ["bot_f1", "bot_recall", "false_positive_rate"],
        "fpr_budget_validation": 0.05,
        "threshold_selection": "validation: grid 0.01 to 0.99 in steps of 0.01",
        "test_policy": "one-time evaluation; never retune against test results",
        "dataset": {"path": DATA_REL, "sha256": sha256_file(data_path)},
        "validation_sources": [
            {"path": str(mlp_details_path.relative_to(ROOT)).replace("\\", "/"),
             "sha256": sha256_file(mlp_details_path)},
            {"path": str(comparison_path.relative_to(ROOT)).replace("\\", "/"),
             "sha256": sha256_file(comparison_path)},
        ],
        "candidates": frozen_candidates,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("\n=== FROZEN VALIDATION PROTOCOL ===")
    print("Primary metric: Bot AP")
    for candidate in frozen_candidates:
        print(
            f"{candidate['name']:<29} "
            f"BestF1 threshold={candidate['thresholds']['best_f1']:.2f}  "
            f"FPR5 threshold={candidate['thresholds']['fpr_le_5pct']:.2f}"
        )
    print(f"Manifest: {MANIFEST_PATH}")
    print("Official test rows and labels have not been inspected; only the full CSV checksum was computed.")


def model_scores(candidate: dict, test_df: pd.DataFrame) -> np.ndarray:
    path = ROOT / candidate["path"]
    if candidate["kind"] == "mlp":
        # Function name is historical; it accepts any dataframe with the required features.
        scores = predict_checkpoint_scores(
            val_df=test_df,
            checkpoint_path=path,
            device=torch.device("cpu"),
        )
    else:
        saved = joblib.load(path)  # Only load trusted local artifacts.
        if saved["feature_columns"] != candidate["features"]:
            raise ValueError(f"Feature mismatch: {candidate['name']}")
        enriched = add_ratio_feature(test_df)
        raw = enriched[candidate["features"]].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("Invalid test feature data")
        x_test = saved["scaler"].transform(np.log1p(raw)).astype(np.float32)
        bot_index = list(saved["model"].classes_).index(1)
        scores = saved["model"].predict_proba(x_test)[:, bot_index]

    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.shape != (len(test_df),)
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError(f"Invalid model scores for {candidate['name']}")
    return scores


def evaluate() -> None:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError("Freeze choices first using --freeze")
    if TEST_RESULTS_PATH.exists():
        raise FileExistsError("Final test results already exist; do not re-evaluate or retune")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest["protocol_version"] != 1 or manifest["selection_basis"] != "validation_only":
        raise ValueError("Unsupported frozen protocol")

    dataset_path = ROOT / manifest["dataset"]["path"]
    if sha256_file(dataset_path) != manifest["dataset"]["sha256"]:
        raise ValueError("Dataset changed since protocol freeze")
    for candidate in manifest["candidates"]:
        if sha256_file(ROOT / candidate["path"]) != candidate["sha256"]:
            raise ValueError(f"Model changed since freeze: {candidate['name']}")
        check_artifact_metadata(candidate)

    # Only here, after the freeze, do we load the official test split.
    df = pd.read_csv(dataset_path, dtype={"id": "string"})
    if df["id"].isna().any() or df["id"].duplicated().any():
        raise ValueError("Missing or duplicate IDs in the full dataset")
    if not df["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Unexpected split labels")
    test_df = df.loc[df["split"] == "test"].copy()
    if len(test_df) != 100_000:
        raise ValueError(f"Expected 100000 official test rows, got {len(test_df)}")
    if not test_df["label"].isin(["human", "bot"]).all():
        raise ValueError("Invalid official test labels")
    y_true = (test_df["label"] == "bot").astype("int64").to_numpy()
    if len(np.unique(y_true)) != 2:
        raise ValueError("Both classes are required for test evaluation")

    print(f"Official test: n={len(test_df):,}; Bots={y_true.sum():,} ({y_true.mean():.2%})")
    records = []
    for candidate in manifest["candidates"]:
        scores = model_scores(candidate, test_df)
        for selection, threshold in candidate["thresholds"].items():
            predictions = (scores > threshold).astype(np.int64)
            metrics = evaluate_predictions(y_true, predictions, scores)
            fp, tn = metrics["fp"], metrics["tn"]
            records.append({
                "model": candidate["name"],
                "selection": selection,
                "validation_threshold": threshold,
                "test_samples": metrics["samples"],
                "test_bot_rate": float(y_true.mean()),
                "test_bot_ap": metrics["bot_ap"],
                "test_bot_f1": metrics["bot_f1"],
                "test_macro_f1": metrics["macro_f1"],
                "test_precision": metrics["tp"] / (metrics["tp"] + fp) if metrics["tp"] + fp else 0.0,
                "test_recall": metrics["tp"] / (metrics["tp"] + metrics["fn"]) if metrics["tp"] + metrics["fn"] else 0.0,
                "test_fpr": fp / (fp + tn) if fp + tn else 0.0,
                "tp": metrics["tp"],
                "fp": fp,
                "fn": metrics["fn"],
                "tn": tn,
            })

    results = pd.DataFrame(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(TEST_RESULTS_PATH, index=False)
    print("\n=== OFFICIAL TEST RESULTS (thresholds frozen on validation) ===")
    print(results[[
        "model", "selection", "validation_threshold", "test_bot_ap",
        "test_bot_f1", "test_precision", "test_recall", "test_fpr",
    ]].round(6).to_string(index=False))
    print(f"\nSaved: {TEST_RESULTS_PATH}")
    print("Reminder: Test FPR may exceed 5%; the 5% budget applied to validation.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="Freeze choices without reading test labels")
    group.add_argument("--evaluate", action="store_true", help="Evaluate the frozen choices once on test")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate()


if __name__ == "__main__":
    main()
