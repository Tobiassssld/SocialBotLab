
import pandas as pd
import pytest

from experiments.analyze_multiseed_thresholds import (
    select_best_f1,
    select_under_fpr,
    summarize_selected_points,
)


def test_select_best_f1():
    rows = [
        {
            "threshold": 0.2,
            "bot_f1": 0.4,
            "bot_recall": 0.8,
            "bot_precision": 0.3,
            "false_positive_rate": 0.3,
        },
        {
            "threshold": 0.5,
            "bot_f1": 0.5,
            "bot_recall": 0.6,
            "bot_precision": 0.45,
            "false_positive_rate": 0.09,
        },
    ]

    result = select_best_f1(rows)

    assert result["threshold"] == pytest.approx(0.5)


def test_select_under_fpr():
    rows = [
        {
            "threshold": 0.2,
            "bot_recall": 0.8,
            "bot_precision": 0.3,
            "false_positive_rate": 0.3,
        },
        {
            "threshold": 0.5,
            "bot_recall": 0.5,
            "bot_precision": 0.45,
            "false_positive_rate": 0.04,
        },
    ]

    result = select_under_fpr(rows, budget=0.05)

    assert result["threshold"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="No feasible"):
        select_under_fpr(rows, budget=0.01)


def test_paired_threshold_summary():
    records = []

    for seed, base_f1, weighted_f1 in [
        (1, 0.40, 0.50),
        (2, 0.42, 0.54),
    ]:
        for variant, f1 in (
            ("baseline", base_f1),
            ("weighted", weighted_f1),
        ):
            records.append({
                "seed": seed,
                "variant": variant,
                "selection": "best_f1",
                "threshold": 0.2,
                "bot_precision": 0.4,
                "bot_recall": 0.6,
                "bot_f1": f1,
                "bot_ap": 0.4,
                "false_positive_rate": 0.1,
            })

    summary = summarize_selected_points(
        pd.DataFrame(records)
    )

    delta = summary.loc[
        (summary["metric"] == "bot_f1")
        & (
            summary["variant"]
            == "weighted_minus_baseline"
        )
    ].iloc[0]

    assert delta["mean"] == pytest.approx(0.11)
    assert delta["std"] == pytest.approx(
        0.01414213562
    )

