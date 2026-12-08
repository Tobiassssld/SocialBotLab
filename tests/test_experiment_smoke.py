
import json
import math

import pandas as pd

from experiments.train_mlp import run_experiment


def test_mlp_experiment_end_to_end(tmp_path):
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
            "human", "bot", "human", "bot",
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
