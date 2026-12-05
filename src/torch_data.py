from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader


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


y_train = train_df["label"]
y_val = val_df["label"]


X_train_log = np.log1p(X_train)
X_val_log = np.log1p(X_val)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_log)
X_val_scaled = scaler.transform(X_val_log)

X_train_tensor = torch.from_numpy(
    X_train_scaled.astype("float32")
)

encoded_labels = (y_train == "bot").astype("int64").to_numpy(copy=True)

y_train_tensor = torch.from_numpy(encoded_labels)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

# print(len(train_dataset))
#
# first_x , first_y = train_dataset[0]
#
# print("First features:", first_x)
# print("First label:", first_y)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for batch_x, batch_y in train_loader:
    batch_x_gpu = batch_x.to(device)
    batch_y_gpu = batch_y.to(device)

    print("Features device:", batch_x_gpu.device)
    print("Labels device:", batch_y_gpu.device)
    print("Features shape:", batch_x_gpu.shape)
    print("Labels shape:", batch_y_gpu.shape)

    break

X_val_tensor = torch.from_numpy(
    X_val_scaled.astype("float32")
)

encoded_val_labels = (y_val == "bot").astype("int64").to_numpy(copy=True)

y_val_tensor = torch.from_numpy(encoded_val_labels)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False
)

print("Validation dataset size:", len(val_dataset))

for batch_x, batch_y in val_loader:
    print("Validation batch features:", batch_x.shape)
    print("Validation batch labels:", batch_y.shape)
    break
