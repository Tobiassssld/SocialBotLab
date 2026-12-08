from pathlib import Path
import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data" / "processed" / "profile_features_labeled.csv"

df = pd.read_csv(data_path, dtype={"id": "string"})

feature_cols = [
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count"
]

train_df = df[df["split"] == "train"].copy()

class_medians = train_df.groupby("label")[feature_cols].median()

print(class_medians)

train_df["following_follower_ratio"] = (
    (train_df["following_count"] + 1) /
    (train_df["followers_count"] + 1)
)

ratio_medians = train_df.groupby("label")["following_follower_ratio"].median()

print(ratio_medians)

ratio = train_df["following_follower_ratio"]

print("missing values:", ratio.isna().sum())

print("infinite values:", np.isinf(ratio).sum())

print("99th percentile:", ratio.quantile(0.99))

print("maximum:", ratio.max())

