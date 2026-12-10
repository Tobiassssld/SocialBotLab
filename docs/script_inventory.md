# Script inventory and Day 21 cleanup plan

This inventory reflects the public `experiments/` tree at commit `7b0cab37d56113962253ca0d8e5667b8280da93b` (December 2026). Paths and dependencies should be checked again after subsequent changes.

## Canonical entry points (retain)

| Entry point | Responsibility | Main input / artifact |
|---|---|---|
| `experiments/extract_profiles.py` | Raw TwiBot-22 profile extraction | `data/twibot22/user.json` to processed profile CSV |
| `experiments/build_dataset.py` | Merge profiles, labels and official splits | Labeled feature CSV |
| `experiments/verify_dataset.py` | Dataset equivalence/integrity checks | Reference and candidate CSV |
| `experiments/train_mlp.py` | Single-run model training/checkpoint | JSON and `.pt` |
| `experiments/run_multiseed.py` | Unweighted-vs-weighted multi-seed runs | Results per seed |
| `experiments/summarize_multiseed.py` | Aggregate weighted/baseline runs | Multi-seed summary CSV |
| `experiments/run_ablation.py` | Train multi-seed leave-one-feature-out variants | `results/ablation/` |
| `experiments/analyze_ablation_thresholds.py` | Evaluate ablation checkpoints across thresholds | Threshold details and summary |
| `experiments/analyze_multiseed_thresholds.py` | Study weighted/unweighted operating points | Multi-seed threshold results |
| `experiments/sweep_thresholds.py` | Restored MLP inference and threshold sweep | Saved checkpoints |
| `experiments/diagnose_features.py` | Profile distributions and Spearman correlations | `results/diagnostics/` |
| `experiments/analyze_paired_errors.py` | Compare selected predictions by tweet bin | Paired-error CSV |
| `experiments/compare_baselines.py` | Train LR and RF baseline and compare with MLP | `results/baselines/` |
| `experiments/compare_feature_sets.py` | Cross-model drop-tweet experiment | Comparative CSV |
| `experiments/final_test.py` | Freeze candidates and evaluate official test once | `results/final/` |

The `experiments/__init__.py` package marker should remain.

## Low-risk archive candidates

The following modules are not referenced by the present production tests or the inspected experiment-to-experiment imports. They serve earlier single-run exploration and are superseded by richer summaries or operating-point evaluations:

- `experiments/compare_mlp.py` → `legacy/compare_mlp.py` — a single-seed weighted-vs-unweighted summary; `summarize_multiseed.py` is the canonical aggregate.
- `experiments/compare_operating_points.py` → `legacy/compare_operating_points.py` — early operating-point reporting; `analyze_multiseed_thresholds.py` is the canonical multi-seed path.
- `experiments/summarize_ablation.py` → `legacy/summarize_ablation.py` — single-seed ablation summary; `run_ablation.py` already writes a five-seed summary.

Use `git mv` (not filesystem deletion) to preserve file history; run tests and check imports afterwards. Documentation or private downstream scripts referring to the old `experiments.*` paths must be updated if needed. The established source file locations are historical; treat the repository tree as the authority after moves.

## Recommended post-21-day consolidation

These are **refactor opportunities**, not prerequisites for publishing the day-21 report:

1. Extract `predict_checkpoint_scores` from `experiments/sweep_thresholds.py` into a reusable inference module under `src/socialbotlab/` and update its imports in paired-error, ablation, comparison and final-test scripts. Avoid behavioural changes to the historical frozen final-test evaluation.
2. Extract `select_best_f1` and `select_under_fpr` from `experiments/analyze_multiseed_thresholds.py` into `src/socialbotlab/evaluation/` with dedicated unit tests.
3. Unify baseline experiment configuration, training, and metrics across `compare_baselines.py` and `compare_feature_sets.py`. Preserve result-schema compatibility and the original chosen candidate list.
4. Add unit tests around the ablation threshold summary and classical-model evaluation for better regression coverage.
5. Provide an explicit artifact policy. `.gitignore` stops new ignored checkpoint files from being added automatically, **but it does not untrack already committed files**. Thirty-one historical `.pt` files were tracked at the audited commit; they are small and include the actual final primary-model checkpoint. Decide whether to retain them for reproducibility or distribute them separately before removing them from Git. The original classical `.joblib` files are currently **not tracked** and are required to satisfy the frozen manifest's existing SHA-256 checks.

## Finalization checks

```powershell
python -m pytest -q
python -m compileall -q src experiments legacy

git status --short
git diff --check
git diff --stat
```

The frozen protocol and official test results in `reports/` are historical research evidence: do not rewrite or re-run the one-time evaluation in order to improve its metrics.
