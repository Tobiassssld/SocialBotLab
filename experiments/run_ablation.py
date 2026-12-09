
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from experiments.train_mlp import run_experiment
from socialbotlab.data.ablation import generate_ablation_configs
from socialbotlab.data.preprocessing import PROFILE_FEATURE_COLUMNS


SEEDS = [42, 101, 202, 303, 404]
EPOCHS = 5


def get_filename(excluded_feature, seed):
    if excluded_feature is None:
        return f"baseline_seed{seed}.json"
    return f"drop_{excluded_feature}_seed{seed}.json"


def check_existing_result(path, selected_features, seed):
    checkpoint_path = path.with_suffix(".pt")

    if not path.exists() and not checkpoint_path.exists():
        return False

    if not path.exists() or not checkpoint_path.exists():
        raise RuntimeError(f"Incomplete experiment: {path}")

    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    config = result["config"]

    valid = (
        config["seed"] == seed
        and config["epochs"] == EPOCHS
        and config["class_weighting"] in (None, "none")
        and result["features"] == selected_features
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    valid = valid and (
        checkpoint["feature_columns"] == selected_features
        and checkpoint["model_config"]["input_dim"] == len(selected_features)
        and checkpoint["model_state_dict"]["fc1.weight"].shape[1]
        == len(selected_features)
    )

    if not valid:
        raise RuntimeError(f"Existing result has mismatched config: {path}")

    return True


def summarize_results(configs, output_dir):
    records = []

    for experiment in configs:
        excluded = experiment["excluded_feature"]
        ap_values = []
        delta_values = []

        for seed in SEEDS:
            baseline_path = output_dir / get_filename(None, seed)
            result_path = output_dir / get_filename(excluded, seed)

            with baseline_path.open("r", encoding="utf-8") as file:
                baseline = json.load(file)

            with result_path.open("r", encoding="utf-8") as file:
                result = json.load(file)

            baseline_ap = baseline["validation"]["bot_ap"]
            bot_ap = result["validation"]["bot_ap"]

            ap_values.append(bot_ap)
            delta_values.append(bot_ap - baseline_ap)

        records.append({
            "excluded_feature": excluded or "baseline",
            "ap_mean": mean(ap_values),
            "ap_std": stdev(ap_values),
            "delta_mean": mean(delta_values),
            "delta_std": stdev(delta_values),
        })

    print("\n=== Multi-seed Ablation Summary ===")
    for record in records:
        print(
            f"{record['excluded_feature']:<26} "
            f"AP={record['ap_mean']:.6f} "
            f"+/- {record['ap_std']:.6f} "
            f"Delta={record['delta_mean']:+.6f} "
            f"+/- {record['delta_std']:.6f}"
        )

    summary_path = output_dir / "ablation_multiseed_summary.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSummary saved to: {summary_path}")


def main():
    data_path = Path("data/processed/profile_features_labeled.csv")
    output_dir = Path("results/ablation")

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    configs = generate_ablation_configs(PROFILE_FEATURE_COLUMNS)

    for seed in SEEDS:
        for experiment in configs:
            excluded = experiment["excluded_feature"]
            selected_features = experiment["selected_features"]

            output_path = output_dir / get_filename(excluded, seed)

            if check_existing_result(output_path, selected_features, seed):
                print(f"SKIP: {output_path.name}")
                continue

            print(f"\nRUN: {output_path.name}")

            run_experiment(
                data_path=data_path,
                output_path=output_path,
                epochs=EPOCHS,
                batch_size=256,
                learning_rate=0.001,
                seed=seed,
                hidden_dim=16,
                class_weighting="none",
                selected_features=selected_features,
            )

    summarize_results(configs, output_dir)


if __name__ == "__main__":
    main()
