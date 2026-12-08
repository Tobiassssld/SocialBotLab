from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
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
y_train = train_df["label"]
X_val = val_df[feature_cols]
y_val = val_df["label"]

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)
y_val_pred = model.predict(X_val_scaled)

report = classification_report(
    y_val,
    y_val_pred,
    zero_division=0
)


balanced_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"

)

balanced_model.fit(X_train_scaled, y_train)
y_val_pred_balanced = balanced_model.predict(X_val_scaled)

balanced_report = classification_report(
    y_val,
    y_val_pred_balanced,
    zero_division=0
)


default_matrix = confusion_matrix(y_val, y_val_pred, labels=["bot", "human"])

balanced_matrix = confusion_matrix(y_val, y_val_pred_balanced, labels=["bot", "human"])

val_proba = balanced_model.predict_proba(X_val_scaled)

bot_proba = val_proba[:, 0]
threshold = 0.7

y_val_pred_07 = np.where(bot_proba >= threshold, "bot", "human")


thresholds = [0.55, 0.58, 0.60]

for threshold in thresholds:
    y_val_multi_pred = np.where(
        bot_proba >= threshold,
        "bot",
        "human"
    )

    y_val_multi_score = f1_score(
        y_val,
        y_val_multi_pred,
        pos_label="bot",
        zero_division=0
    )

    print(
        "Threshold:", threshold,
        "Predicted Bots:", (y_val_multi_pred == "bot").sum(),
        "Bot F1:", y_val_multi_score
    )
