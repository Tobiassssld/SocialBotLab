from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import f1_score

project_root = Path(__file__).resolve().parents[1]
data_path = project_root / "data" / "processed" / "profile_features_labeled.csv"

df = pd.read_csv(data_path, dtype={"id": "string"})

feature_cols = [
    "followers_count",
    "following_count",
    "tweet_count",
    "listed_count"
]

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "val"]

X_train = train_df[feature_cols]
X_val = val_df[feature_cols]

y_train = train_df["label"]
y_val = val_df["label"]

train_quantile = train_df[feature_cols].quantile([0.5, 0.9, 0.99])
train_max = train_df[feature_cols].max()

print("Feature quantiles:")
print(train_quantile)

print("\nFeature maximums:")
print(train_max)

X_train_log = np.log1p(X_train)
X_val_log = np.log1p(X_val)

print("Original median:")
print(X_train.median())

print("Log-transformed median:")
print(X_train_log.median())

print("Train shape:", X_train_log.shape)
print("Val shape:", X_val_log.shape)

scaler = StandardScaler()

X_train_log_scaled = scaler.fit_transform(X_train_log)
X_val_log_scaled = scaler.transform(X_val_log)

log_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

log_model.fit(X_train_log_scaled, y_train)
y_val_log_pred = log_model.predict(X_val_log_scaled)

report = classification_report(
    y_val,
    y_val_log_pred,
    zero_division=0
)

print("Class order:", log_model.classes_)

val_log_proba = log_model.predict_proba(X_val_log_scaled)

bot_log_proba = val_log_proba[:, 0]

print("Minimum:", bot_log_proba.min())
print("Median:", np.median(bot_log_proba))
print("Maximum:", bot_log_proba.max())



thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]

for threshold in thresholds:
    y_val_threshold_pred = np.where(
        bot_log_proba >= threshold,
        "bot",
        "human"
    )

    y_val_log_score = f1_score(
        y_val,
        y_val_threshold_pred,
        pos_label="bot",
        zero_division=0
    )

    print(
        "Threshold:", threshold,
        "Predicted Bots:", (y_val_threshold_pred == "bot").sum(),
        "Bot F1:", y_val_log_score
    )

best_threshold = 0.5

best_pred = np.where(
    bot_log_proba >= best_threshold,
    "bot",
    "human"
)

log_matrix = confusion_matrix(
    y_val,
    best_pred,
    labels=["bot", "human"]
)

print(log_matrix)