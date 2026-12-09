
import pandas as pd
import pytest

from experiments.summarize_multiseed import (
    load_runs,
    summarize_runs,
)


def test_paired_summary():
    details = pd.DataFrame({
        "seed": [1, 1, 2, 2],
        "variant": [
            "baseline", "weighted",
            "baseline", "weighted",
        ],
        "bot_f1": [0.2, 0.6, 0.4, 0.8],
        "macro_f1": [0.3, 0.5, 0.4, 0.6],
        "bot_ap": [0.3, 0.31, 0.35, 0.32],
        "bot_precision": [0.2, 0.5, 0.3, 0.6],
        "bot_recall": [0.2, 0.7, 0.4, 0.8],
        "false_positive_rate": [0.1, 0.3, 0.2, 0.4],
    })

    summary = summarize_runs(details)

    f1_rows = summary.loc[
        summary["metric"] == "bot_f1"
    ]

    baseline = f1_rows.loc[
        f1_rows["variant"] == "baseline"
    ].iloc[0]

    delta = f1_rows.loc[
        f1_rows["variant"] == "weighted_minus_baseline"
    ].iloc[0]

    assert baseline["mean"] == pytest.approx(0.3)
    assert baseline["std"] == pytest.approx(
        0.1414213562
    )

    assert delta["mean"] == pytest.approx(0.4)
    assert delta["std"] == pytest.approx(0.0)


def test_missing_experiment_detected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_runs(
            results_dir=tmp_path,
            seeds=[42],
        )
