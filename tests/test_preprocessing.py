import pandas as pd
import pytest
import numpy as np

from socialbotlab.data.preprocessing import (
    PROFILE_FEATURE_COLUMNS,
    add_ratio_feature,
    prepare_scaled_features,
)


def test_ratio_calculation():
    df = pd.DataFrame({
        "followers_count": [100, 0],
        "following_count": [10, 0],
    })

    result = add_ratio_feature(df)

    assert result["following_follower_ratio"].tolist() == pytest.approx([
        11 / 101,
        1.0,
    ])


def test_input_not_modified():
    df = pd.DataFrame({
        "followers_count": [100],
        "following_count": [10],
    })

    result = add_ratio_feature(df)

    assert "following_follower_ratio" not in df.columns
    assert "following_follower_ratio" in result.columns
    assert result is not df


def test_missing_columns():
    df = pd.DataFrame({
        "followers_count": [100],
    })

    with pytest.raises(ValueError, match="following_count"):
        add_ratio_feature(df)

def test_prepare_scaled_features():
    train_df = pd.DataFrame({
        "followers_count": [10, 100, 1000],
        "following_count": [5, 50, 500],
        "tweet_count": [2, 20, 200],
        "listed_count": [0, 1, 10],
    })

    val_df = pd.DataFrame({
        "followers_count": [20, 200],
        "following_count": [10, 100],
        "tweet_count": [5, 50],
        "listed_count": [1, 5],
    })

    X_train, X_val, scaler = prepare_scaled_features(
        train_df,
        val_df,
    )

    assert X_train.shape == (3, 5)
    assert X_val.shape == (2, 5)

    assert X_train.dtype == np.float32
    assert X_val.dtype == np.float32

    assert len(scaler.mean_) == 5


def test_scaler_fitted_only_on_train():
    train_df = pd.DataFrame({
        "followers_count": [10, 100],
        "following_count": [5, 50],
        "tweet_count": [2, 20],
        "listed_count": [0, 1],
    })

    val_df = pd.DataFrame({
        "followers_count": [10000],
        "following_count": [5000],
        "tweet_count": [2000],
        "listed_count": [100],
    })

    _, _, scaler = prepare_scaled_features(train_df, val_df)

    expected_train_features = add_ratio_feature(train_df)
    expected_train_log = np.log1p(
        expected_train_features[PROFILE_FEATURE_COLUMNS].to_numpy()
    )

    np.testing.assert_allclose(
        scaler.mean_,
        expected_train_log.mean(axis=0),
    )