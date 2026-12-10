# SocialBotLab — Research Report

**Project:** Profile-Based Social Bot Detection on TwiBot-22  
**Status:** Completed 21-day experimental study; final official-test analysis frozen  
**Primary model-selection metric:** Bot Average Precision (AP)

## 1. Research questions

This study examines how a compact set of user-profile statistics contributes to bot detection, whether feature ablation changes performance across evaluation criteria, and whether a small neural network provides benefits over classical machine-learning baselines.

The core questions are:

1. How do class weighting and decision-threshold selection alter an imbalanced bot detector's apparent performance?
2. Which profile features contribute to five-seed validation AP, and are those contributions stable across metrics?
3. Does the distribution of `tweet_count` vary across official splits and activity groups?
4. Does a profile-feature MLP outperform classical classifiers, and does the validation-based ranking generalize to the official test split?

## 2. Dataset and feature representation

TwiBot-22 supplies official train/validation/test splits. The processed study dataset includes **700,000 train users (54,586 bots)**, **200,000 validation users (55,913 bots)**, and **100,000 test users (29,444 bots)**. The corresponding bot rates are **7.80%**, **27.96%**, and **29.44%**. Dataset and profile extraction code are retained, but raw data are not stored in Git.

The full profile feature set is:

- `followers_count`
- `following_count`
- `tweet_count`
- `listed_count`
- `following_follower_ratio = (following_count + 1) / (followers_count + 1)`

Features are transformed using `log1p`, then standardized with statistics fitted only on the training partition. Labels are encoded as `human=0` and `bot=1`. The official test partition was withheld until candidate models and thresholds were frozen.

## 3. Models and protocol

**MLP:** one hidden fully connected layer with 16 hidden units and ReLU, two output logits. Five epochs, batch size 256, Adam learning rate 0.001, cross-entropy. Multiple experiments compared unweighted and balanced-loss training. Five seeds were used for multi-seed experiments: **42, 101, 202, 303, 404**.

**Logistic regression:** scikit-learn `LogisticRegression(max_iter=1000, random_state=42, class_weight=None)`.

**Random forest:** scikit-learn `RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20, random_state=42, class_weight=None, n_jobs=-1)`.

For the classical models, the comparisons were run with the same five features and train-fitted preprocessing as the MLP, using seed 42. A four-feature experiment removed `tweet_count` from each model. These fixed configurations were **not** optimized through a comprehensive hyperparameter search.

Decision thresholds were scanned from 0.01 to 0.99 in increments of 0.01 on validation. Two kinds of operating points were identified: maximum validation Bot F1, and maximum validation Bot recall among thresholds whose validation FPR was at most 5%. An additional multi-seed experiment evaluated FPR budgets of 1%, 5%, 10%, and 20%.

**Primary selection:** the four-feature MLP (excluding `tweet_count`) was selected based on validation AP. Logistic regression and random forest, both using five features, were frozen as comparison baselines. Candidate configurations, threshold selections and model-file hashes were recorded in `reports/frozen_protocol.json` before the official test was inspected.

## 4. Findings: validation ablation and threshold sensitivity

The five-seed leave-one-out MLP ablation produced:

| Removed feature | Mean validation Bot AP | SD across seeds | Paired ΔAP vs. full-feature MLP |
|---|---:|---:|---:|
| None (baseline) | 0.413777 | 0.001221 | — |
| `followers_count` | 0.410037 | 0.001488 | −0.003740 |
| `following_count` | 0.413004 | 0.001687 | −0.000773 |
| `tweet_count` | **0.418463** | 0.000606 | **+0.004686** |
| `listed_count` | 0.412493 | 0.001659 | −0.001285 |
| `following_follower_ratio` | 0.412177 | 0.001860 | −0.001601 |

Dropping `tweet_count` increased AP but decreased the **mean best validation Bot F1** from **0.498859 to 0.495448** (paired difference **−0.003411**). Under the validation FPR<=5% selection, mean Bot recall declined from **0.116592 to 0.114997** (paired difference **−0.001595**). This establishes that the benefit in AP did not carry over to these selected classification operating points.

The result concerns the contribution of the feature **conditional on the rest of the feature set and the current training configuration**. The engineered following/follower ratio also uses the two underlying count features; single-feature ablation is not independent causal attribution.

## 5. Findings: feature diagnostics and paired error analysis

The median raw `tweet_count` for **humans** was **6,820 (train)** versus **1,229 (validation)**. For **bots**, the median was **166 (train)** versus **404 (validation)**. Among bots, Spearman correlation between `tweet_count` and `followers_count` decreased from **0.7687 (train)** to **0.5219 (validation)**. This is evidence of descriptive class-conditional distribution and association changes across splits.

At seed 42, using each MLP's own validation-selected FPR<=5% threshold (full-feature 0.34, drop-tweet 0.33):

- Full-feature MLP: **6,574 true positives**, **6,779 false positives** on validation.
- Four-feature MLP: **6,089 true positives**, **6,070 false positives** on validation.
- For true bots with **zero tweets**, bot recall increased from **36.89% to 55.67%** when `tweet_count` was removed; human FPR in the corresponding zero-tweet group rose from **26.92% to 37.76%**.
- For true bots with **101–1,000 tweets**, recall fell from **10.95% to 6.38%**.

The models' actual validation FPR values differed, despite using the same FPR budget. These comparisons locate activity groups affected by feature removal, but do not by themselves establish why AP changed or imply a causal mechanism.

## 6. Findings: cross-model comparison (validation, seed 42)

| Model | Feature set | Validation Bot AP | Best validation Bot F1 | Recall with validation FPR<=5% |
|---|---|---:|---:|---:|
| MLP | All five | 0.412743 | 0.499062 | 0.117576 |
| MLP | Drop `tweet_count` | **0.418007** | 0.495213 | 0.108901 |
| Logistic regression | All five | 0.414168 | 0.494490 | 0.120920 |
| Logistic regression | Drop `tweet_count` | 0.413109 | 0.492647 | 0.123817 |
| Random forest | All five | 0.413070 | **0.500588** | 0.112478 |
| Random forest | Drop `tweet_count` | 0.412452 | 0.494617 | 0.096722 |

For this single-seed experiment, removing `tweet_count` improved MLP AP but slightly reduced logistic regression and random forest AP. The result is consistent with model-dependent feature utility under the fixed hyperparameters. Multiple classical-model seeds and other hyperparameters were not evaluated.

## 7. Frozen official test results

The final protocol specified three candidates and two frozen thresholds each. Its primary metric was Bot AP. The test set contained **100,000 users**, including **29,444 bots**.

| Model | Frozen best-F1 threshold | Test Bot AP | Test Bot F1 at that threshold | Frozen FPR<=5%-validation threshold | Test recall at FPR-budget threshold | Actual test FPR at budget threshold |
|---|---:|---:|---:|---:|---:|---:|
| MLP, drop `tweet_count` | 0.08 | 0.473572 | 0.534803 | 0.33 | 0.152119 | 0.047934 |
| Logistic regression, all five | 0.08 | **0.483051** | 0.532396 | 0.31 | **0.222320** | **0.071333** |
| Random forest, all five | 0.09 | 0.469983 | **0.537300** | 0.38 | 0.114251 | 0.038778 |

The primary MLP achieved **0.473572 test AP**, whereas logistic regression achieved **0.483051**. Therefore the validation AP ranking **did not generalize** to test; the primary model has been retained as the originally chosen candidate, rather than re-selected according to test outcomes.

At the validation-frozen FPR-budget threshold, logistic regression's **7.13% test FPR** exceeded the **5%** limit used during validation threshold selection. The MLP attained **4.79% test FPR** and **15.21% bot recall**. At best-F1 thresholds, all models had roughly **47–49% test FPR**, underscoring a substantial trade-off between high recall and false-positive burden.

All metrics in the table are available in `reports/official_test_results.csv`; the original selections and SHA-256 hashes are in `reports/frozen_protocol.json`. The final test was a **one-time evaluation of previously selected candidates**, without test-based retuning.

## 8. Threats to validity and limitations

1. **Distribution differences:** large changes in bot prevalence and class-conditional profile distributions complicate transferring performance interpretations between splits. AP is sensitive to class prevalence.
2. **Feature scope:** five numerical profile variables cannot represent the full text, temporal behaviour, or network relations involved in social bot detection.
3. **Limited baseline search:** classical model results reflect fixed hyperparameters and a single seed. Multi-seed uncertainty was estimated for MLP ablations, but not equivalently for all model families.
4. **Validation reuse:** repeated validation-based selection, including feature ablation and thresholds, can overstate apparent performance. The frozen test addresses the selected models' final evaluation, not every exploratory comparison.
5. **Threshold resolution:** a 0.01 grid produces approximate operating points; models can operate at different actual FPRs within the same nominal budget.
6. **Statistical uncertainty:** confidence intervals, significance tests, and formal causal attribution were not established in this study.
7. **Artifact availability:** the historical freeze manifest contains checksums of the dataset and three model artifacts. The original classical `.joblib` artifacts remain untracked and are needed for exact hash-verifiable repetition of the historical test execution.

## 9. Next research directions

Possible extensions include matched-FPR comparisons with finer threshold grids, model-score calibration and prevalence-shift analysis, validation of feature associations under controlled resampling, text and temporal behavioural features, and graph-derived measures such as degree, PageRank, and community structure. Such extensions should use a new and clearly separated evaluation protocol rather than altering the completed official-test selection.

## 10. Artifacts and audit trail

- `reports/ablation_multiseed_summary.csv`: five-seed AP ablation and paired changes.
- `reports/ablation_threshold_summary.csv`: multi-seed threshold findings.
- `reports/ablation_threshold_details.csv`: individual seed/feature operating points.
- `results/diagnostics/feature_distributions.csv`: split-conditional feature summaries.
- `results/diagnostics/tweet_correlations.csv`: Spearman feature associations.
- `results/diagnostics/paired_errors_by_tweet_count.csv`: activity-bin paired error analysis.
- `results/baselines/model_comparison_seed42.csv` and `feature_set_comparison_seed42.csv`: single-seed classical-vs-MLP comparisons.
- `reports/frozen_protocol.json`: pre-test selections, thresholds, and hashes.
- `reports/official_test_results.csv`: official independent test outcomes.

## Reference

Feng, S., et al. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection*. NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2206.04564
