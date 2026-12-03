from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import average_precision_score
from model_evaluation import evaluate_predictions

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
val_df = df[df["split"] == "val"].copy()



train_df["following_follower_ratio"] = (
    (train_df["following_count"] + 1) /
    (train_df["followers_count"] + 1)
)

val_df["following_follower_ratio"] = (
    (val_df["following_count"] + 1) /
    (val_df["followers_count"] + 1)
)

train_ratio_medians = train_df.groupby("label")["following_follower_ratio"].median()
val_ratio_medians = val_df.groupby("label")["following_follower_ratio"].median()

feature_cols.append("following_follower_ratio")

X_train = train_df[feature_cols]
X_val = val_df[feature_cols]

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Feature columns:", X_train.columns.tolist())


y_train = train_df["label"]
y_val = val_df["label"]


X_train_log = np.log1p(X_train)
X_val_log = np.log1p(X_val)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_log)
X_val_scaled = scaler.transform(X_val_log)


ratio_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

ratio_model.fit(X_train_scaled, y_train)


y_val_pred = ratio_model.predict(X_val_scaled)


print(classification_report(
    y_val,
    y_val_pred,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_val,
    y_val_pred,
    labels=["bot", "human"]
))

print("Class order:", ratio_model.classes_)

bot_index = list(ratio_model.classes_).index("bot")
bot_scores = ratio_model.predict_proba(X_val_scaled)[:, bot_index]

# y_val_binary = (y_val == "bot").astype(int)
#
# bot_ap = average_precision_score(
#     y_val_binary,
#     bot_scores
# )
#
# print(bot_ap)

metrics = evaluate_predictions(
    y_val,
    y_val_pred,
    bot_scores
)

print("Evaluation metrics:", metrics)