from pathlib import Path
import pandas as pd

project_root = Path(__file__).resolve().parents[1]

feature_path = project_root / "data" / "processed" / "profile_features_full.csv"
label_path = project_root / "data" / "twibot22" / "label.csv"
split_path = project_root / "data" / "twibot22" / "split.csv"

feature_df = pd.read_csv(feature_path, dtype={"id": "string"})
label_df = pd.read_csv(label_path, dtype={"id": "string"})
split_df = pd.read_csv(split_path, dtype={"id": "string"})
output_path = project_root / "data" / "processed" / "profile_features_labeled.csv"



inner_df = feature_df.merge(
    label_df,
    on="id",
    how="inner",
    validate="one_to_one"
)

merged_df = inner_df.merge(
    split_df,
    on="id",
    how="inner",
    validate="one_to_one"
)

print("Merged shape:", merged_df.shape)
print("Columns:", merged_df.columns.tolist())

print(pd.crosstab(merged_df["split"], merged_df["label"]))

merged_df.to_csv(output_path, index=False)

if output_path.is_file() and output_path.stat().st_size > 0:
    print(f"CSV saved successfully: {output_path}")
    print(f"Total records: {len(merged_df)}")
else:
    print("CSV file is missing or empty.")
