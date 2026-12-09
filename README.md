
# SocialBotLab

[![Python CI](https://github.com/Tobiassssld/SocialBotLab/actions/workflows/tests.yml/badge.svg)](https://github.com/Tobiassssld/SocialBotLab/actions/workflows/tests.yml)

**A reproducible research project for social bot detection, feature engineering, and machine learning evaluation.**

SocialBotLab investigates how different categories of user information contribute to automated social bot detection. The current implementation establishes a profile-feature baseline on TwiBot-22, with a modular PyTorch training pipeline, validation metrics, automated tests, and experiment artifacts.

The longer-term research scope includes behavioural, textual, and network-based features, model comparison, ablation studies, and error analysis.

## Current Implementation

- Profile-based feature extraction and engineering
- Logistic Regression exploratory baselines (legacy scripts)
- PyTorch MLP classification baseline
- Train-only StandardScaler fitting to prevent validation leakage
- Official TwiBot-22 train/validation splits
- Bot F1, Macro F1, Average Precision, and confusion matrix
- Configurable MLP training through a command-line interface
- Experiment results and model checkpoint generation
- Automated unit and end-to-end smoke tests with GitHub Actions

**Current feature scope:** Five profile-derived numerical features. Textual and network-based model components remain planned work.

## Project Structure

```text
SocialBotLab/
├── .github/workflows/tests.yml
├── experiments/
│   └── train_mlp.py
├── src/
│   ├── socialbotlab/
│   │   ├── data/
│   │   │   ├── dataset.py
│   │   │   └── preprocessing.py
│   │   ├── models/mlp.py
│   │   ├── training/trainer.py
│   │   └── evaluation/metrics.py
│   └── [legacy exploration scripts]
├── tests/
├── results/
│   └── mlp_baseline_seed42.json
├── pyproject.toml
└── README.md
```

## Installation

Python 3.13 is used for the current development and CI environments.

```bash
git clone https://github.com/Tobiassssld/SocialBotLab.git
cd SocialBotLab

python -m venv .venv
```

Activate the virtual environment:

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install -e ".[dev]"
```

For CPU-only environments, install a CPU build of PyTorch following the official PyTorch installation instructions. The CI workflow provides a tested Linux CPU setup.

## Dataset

Experiments use [TwiBot-22](https://github.com/LuoUndergradXJTU/TwiBot-22), a Twitter bot detection benchmark published at NeurIPS 2022.


### End-to-End Data Preparation

After obtaining TwiBot-22 from the official source, place
`user.json`, `label.csv`, and `split.csv` under `data/twibot22/`.

Extract profile features:

```bash
python -m experiments.extract_profiles
```

Merge extracted features with labels and official splits:

```bash
python -m experiments.build_dataset
```

Train and evaluate the MLP:

```bash
python -m experiments.train_mlp --epochs 5 --seed 42
```

The complete data preparation pipeline was verified against
the original processed dataset, with matching user IDs,
feature values, labels, and split assignments across
1,000,000 records.

Raw datasets are excluded from version control.


The official dataset is obtained separately under its access conditions. Dataset files are excluded from this repository.

The MLP experiment expects a locally prepared CSV:

```text
data/processed/profile_features_labeled.csv
```

Required columns:

```text
id,followers_count,following_count,tweet_count,listed_count,label,split
```

Labels are `human` and `bot`. Training and validation use the official `train` and `val` assignments.

See `data/README.md` for preparation details.

## Feature Engineering

The current baseline uses:

1. `followers_count`
2. `following_count`
3. `tweet_count`
4. `listed_count`
5. `following_follower_ratio`

The ratio is calculated as:

```python
(following_count + 1) / (followers_count + 1)
```

All five features undergo `log1p` transformation followed by standardization.

The StandardScaler is fitted exclusively on training samples and reused for validation.

## Run the MLP Baseline

Once the processed dataset is available:

```bash
python -m experiments.train_mlp --epochs 5 --seed 42
```

Additional arguments include:

```bash
python -m experiments.train_mlp \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --hidden-dim 32 \
  --seed 42 \
  --device cpu \
  --output-path results/mlp_experiment.json
```

The experiment produces:

- A JSON record containing configuration, losses, and validation metrics
- A `.pt` checkpoint containing model parameters and preprocessing statistics

Checkpoints are excluded from Git by default.

## Validation Results

The following results are from the current modular MLP baseline, using seed 42, five epochs, Adam, and unweighted CrossEntropyLoss.

| Metric | Validation result |
|---|---:|
| Bot F1 | 0.000143 |
| Macro F1 | 0.418786 |
| Bot Average Precision | 0.412743 |
| True Positives | 4 |
| False Positives | 25 |
| False Negatives | 55,909 |
| True Negatives | 144,062 |

Dataset partition sizes:

| Split | Samples | Bots |
|---|---:|---:|
| Train | 700,000 | 54,586 |
| Validation | 200,000 | 55,913 |

The model predicts very few accounts as bots at the default decision threshold, resulting in extremely low bot recall and F1. Average Precision provides a separate assessment of score ranking across thresholds.

These results represent an initial, unoptimized baseline and are retained to support subsequent controlled experiments.

The official test split has not been used for model selection or the reported validation metrics.

Full experiment metadata is available in `results/mlp_baseline_seed42.json`.


## Automated Testing

```bash
python -m pytest tests/ -q
```

The current test suite contains 27 tests covering:

- Profile extraction and preprocessing
- Dataset merging and integrity checks
- Train/validation data preparation
- MLP forward propagation and parameter updates
- Evaluation metrics
- End-to-end data and model pipeline smoke tests

Legacy exploratory scripts and their historical tests are
preserved separately under `legacy/`.

GitHub Actions runs the production test suite with Python
3.13 and CPU-only PyTorch.


[//]: # (## Research Roadmap)

[//]: # ()
[//]: # (- [x] Profile feature engineering)

[//]: # (- [x] Initial Logistic Regression exploration)

[//]: # (- [x] Modular PyTorch MLP baseline)

[//]: # (- [x] Experiment metrics and checkpoint artifacts)

[//]: # (- [x] Automated CI testing)

[//]: # (- [ ] Class-weighted training)

[//]: # (- [ ] Decision-threshold analysis)

[//]: # (- [ ] Multi-seed evaluation)

[//]: # (- [ ] Feature ablation and error analysis)

[//]: # (- [ ] Network-based features and graph analysis)

[//]: # (- [ ] Textual and behavioural feature integration)

[//]: # (- [ ] Consolidated research comparison and reporting)

## Reproducibility Notes

Random seeds and experiment parameters are recorded, and the data pipeline avoids fitting preprocessing statistics on validation samples.

Results can vary across hardware, software versions, and numerical backends. Exact cross-platform deterministic reproduction is not yet guaranteed.

The project includes reusable modules and reproducible experiments from an already prepared feature CSV. Full raw-data extraction is still being consolidated into the new pipeline.

## Dataset Reference

Feng, S. et al. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection*. NeurIPS Datasets and Benchmarks.

- [Paper](https://arxiv.org/abs/2206.04564)
- [Official repository](https://github.com/LuoUndergradXJTU/TwiBot-22)
- [Project website](https://twibot22.github.io/)

## Project Status

Active independent research and engineering development.
