
# Dataset Preparation

SocialBotLab currently uses the TwiBot-22 benchmark.

## Access

Obtain the dataset through the official project:

https://github.com/LuoUndergradXJTU/TwiBot-22

Follow the dataset maintainers' access instructions and applicable redistribution conditions.

Raw TwiBot-22 data is not included in this repository.

## Local Directory Layout

```text
data/
├── README.md
├── twibot22/
│   ├── user.json
│   ├── label.csv
│   └── split.csv
└── processed/
    ├── profile_features_full.csv
    └── profile_features_labeled.csv
```

Other official dataset files may be stored locally as needed.

## Profile Features

The feature extraction logic is available in:

- `src/profile_features.py`
- `src/batch_writer.py`

The intermediate `profile_features_full.csv` contains one row per extracted user with these columns:

```text
id,followers_count,following_count,tweet_count,listed_count
```

The existing repository provides the extraction helper functions. A unified command-line program to stream the raw `user.json` into this intermediate CSV is still planned.

## Merge Labels and Splits

Once `profile_features_full.csv`, `label.csv`, and `split.csv` have been prepared, run:

```bash
python src/build_dataset.py
```

This merges records using user IDs and writes:

```text
data/processed/profile_features_labeled.csv
```

The merge uses one-to-one validation to detect duplicate join keys.

## Training Input

The MLP experiment consumes the labeled feature CSV.

Required columns:

```text
id,followers_count,following_count,tweet_count,listed_count,label,split
```

The current implementation uses the official training and validation assignments.

## Data Handling

Original dataset files and derived user-level datasets are excluded from Git version control.

The repository tracks code, tests, documentation, and aggregate experiment metrics.
