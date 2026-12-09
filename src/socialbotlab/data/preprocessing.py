import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def add_ratio_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the smoothed following-to-follower ratio.

    The input DataFrame is not modified.

    Args:
        df: DataFrame containing followers_count and following_count.

    Returns:
        A new DataFrame with the following_follower_ratio column.

    Raises:
        ValueError: If required columns are missing.
    """
    required_cols = {"followers_count", "following_count"}
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(
            f"Missing required columns: {sorted(missing_cols)}"
        )

    result = df.copy()

    result["following_follower_ratio"] = (
        (result["following_count"] + 1)
        / (result["followers_count"] + 1)
    )

    return result

PROFILE_FEATURE_COLUMNS = [
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count",
    "following_follower_ratio",
]


def prepare_scaled_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    selected_features: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Prepare profile features for model training and validation.

    Pipeline:
        1. Add following/follower ratio.
        2. Apply log1p transformation.
        3. Fit StandardScaler on training data.
        4. Transform validation data using the training scaler.
        5. Return float32 feature arrays.

    Returns:
        X_train_scaled, X_val_scaled, fitted_scaler
    """

    if selected_features is None:
        selected_features = PROFILE_FEATURE_COLUMNS.copy()

    train_features = add_ratio_feature(train_df)
    val_features = add_ratio_feature(val_df)

    X_train = train_features[selected_features].to_numpy(
        dtype=np.float64
    )

    X_val = val_features[selected_features].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Feature data contains NaN or infinite values.")

    if (X_train < 0).any() or (X_val < 0).any():
        raise ValueError("Profile features must be non-negative.")

    X_train_log = np.log1p(X_train)
    X_val_log = np.log1p(X_val)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_log)
    X_val_scaled = scaler.transform(X_val_log)

    return (
        X_train_scaled.astype(np.float32),
        X_val_scaled.astype(np.float32),
        scaler,
    )