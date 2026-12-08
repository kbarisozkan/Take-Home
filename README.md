# CENG463 Take-Home Midterm – Reproducible Code

Classification dataset (Q1, Q2, Q4, Q5): **Adult**, OpenML id 1590, version 2
(<https://www.openml.org/d/1590>), target `class` with positive label `>50K`.

Regression dataset (Q3): **California Housing** (`sklearn.datasets.fetch_california_housing`),
target `MedHouseVal` in units of 100,000 USD (MAE and RMSE are reported in the same unit).

Global random seed: **42** (`src/config.py`). The train/validation/test split is created
once, before any transformation, and stored in `data/splits.json`. All later questions load
it through `src.data.get_partition`. The test partition is locked
(`get_partition("test")` raises an error) until the single final evaluation in Q5e.

## Setup

Python 3.14.7 (Windows 10). From the project root:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate
pip install -r requirements.txt
```

## Run

All commands run from the project root.

```bash
python -m src.run_q1                # every Q1 step in the order below

# or step by step
python -m src.env_info              # results/environment.txt
python -m src.data                  # download OpenML Adult v2 -> data/raw/
python -m src.q1_split              # Q1b: data/splits.json + split tables/figure
python -m src.q1_audit              # Q1a: dataset audit (needs splits.json)
python -m src.q1_pipeline           # Q1c: fit preprocessing on train, record its output
python -m src.q1_leakage            # Q1d: valid vs INVALID procedures, same CV folds
python -m src.q1_protocol_diagram   # Q1e: protocol diagram

python -m src.run_q2                # every Q2 step in the order below (~10 min, k-NN dominates)

# or step by step
python -m src.q2_tune               # Q2a-b: grid search, refit best models on train
python -m src.q2_evaluate           # Q2c: validation metrics, OOF + validation predictions
python -m src.q2_imbalance          # Q2d: class_weight / oversampling / OOF threshold
python -m src.q2_errors             # Q2e: misclassified validation rows, FP/FN by group

python -m src.run_q3                # every Q3 development step below (~10 min)

# or step by step
python -m src.q3_data               # download -> data/raw/, data/splits_q3.json, CV folds
python -m src.q3_audit              # Q3a audit, correlation heatmap, VIF
python -m src.q3_models             # Q3b/d/e tuning, train/CV/val metrics, freeze config
python -m src.q3_complexity         # Q3c polynomial / depth complexity + learning curves
python -m src.q3_regularization     # Q3d Ridge/Lasso CV, coefficient paths, sparsity
python -m src.q3_residuals          # Q3e residual plots and tables

python -m src.q3_final_test         # ONCE, after run_q3: frozen Q3 models on the locked test set

python -m src.run_q4                # every Q4 step below (about 2 h on 4 cores; AdaBoost tuning dominates)

# or step by step
python -m src.q4_tune               # Q4a-d tuning of DT, RF, AdaBoost, GB (+ grid-edge table)
python -m src.q4_tune --models forest gboost   # optional: re-tune only some models, merge tables
python -m src.q4_tree               # Q4b gini vs entropy, depth-3 tree, rules, leaf table
python -m src.q4_forest             # Q4c RF sweeps, OOB, tree correlation
python -m src.q4_boosting           # Q4d staged train/validation curves
python -m src.q4_compare            # Q4e comparison incl. Q2 LR, importance, stored predictions

# with little free memory (< 2 GB) use fewer worker processes, e.g.
python -m src.q4_boosting --n-jobs 2
python -m src.q4_compare --n-jobs 2
python -m src.q4_boosting --plot-only          # redraw the Q4d figure from the stored table

python -m src.run_q5                # Q5a-d and freezing of the selection (~25 min, n_jobs <= 2); no test data
python -m src.q5_final_test         # ONCE, after run_q5: all frozen Adult candidates on the locked test set

# or step by step
python -m src.q5_cv                 # Q5a fold-level CV scores from stored OOF predictions
python -m src.q5_robustness         # Q5b MCAR and Gaussian-noise robustness on validation
python -m src.q5_bootstrap          # Q5c paired bootstrap of macro-F1 differences
python -m src.q5_timing             # Q5d input: single-core training / inference time (run alone)
python -m src.q5_selection          # Q5d multi-criteria table + sensitivity, Q5e freeze JSON

python -m src.make_report_tables    # report/tables/*.tex + number macros from results/ (reads no test data)
cd report && latexmk -pdf main.tex  # compile report/main.pdf (MiKTeX or TeX Live with latexmk)
```

`src.q5_final_test` checks the SHA-256 of every frozen model file and of the data, split, prediction
and Q5 input files against `results/models/q5_final_selection.json`, and refuses to run again once
`results/models/q5_test_evaluation_log.json` or `results/tables/q5_test_metrics.csv` exists;
`src.q5_selection` refuses to run and `src.q5_timing` does not re-measure after the test evaluation.

`src.q3_final_test` checks the SHA-256 of `data/splits_q3.json` and of every frozen model file
against `results/models/q3_final_config.json`, and refuses to run again once
`results/tables/q3_test_metrics.csv` exists.

`src.data` downloads only when `data/raw/adult_openml_v2.csv` is missing. `src.q1_split`
refuses to overwrite `data/splits.json` if a re-created split differs from the stored one.

## Layout

```
data/raw/                 raw OpenML CSV + metadata (SHA-256, download time)
data/splits.json          fixed row indices for train / val / test
data/cv_folds_train.json  fold id (0-4) of every training row, StratifiedKFold(5, seed 42)
data/raw/california_housing.csv (+ metadata)   Q3 raw data
data/splits_q3.json       Q3 fixed row indices (stratified on 10 target quantile bins)
data/cv_folds_q3_train.json  Q3 fold id of every training row, KFold(5, shuffle, seed 42)
data/sklearn_cache/       scikit-learn download cache (can be deleted)
data/openml_cache/        OpenML download cache (can be deleted)
src/config.py             seed, paths, column lists, excluded features
src/data.py               loading, feature/target extraction, split access
src/preprocessing.py      shared leakage-safe ColumnTransformer (scaled / unscaled / binned)
src/plotting.py           shared figure style
src/cv.py                 fixed CV folds inside the training partition
src/metrics.py            shared metrics, per-class table, OOF threshold search
src/imbalance.py          training-only random oversampling meta-estimator
src/q1_*.py … src/q5_*.py question scripts
src/run_q1.py … run_q5.py run all steps of a question
results/models/           fitted pipelines (joblib; not in the submission ZIP, see Packaging note) and selection/threshold JSON files
results/predictions/      OOF (train) and validation predictions for Q4/Q5
results/tables/           CSV tables
results/figures/          PNG figures
results/environment.txt   hardware/software summary
src/make_report_tables.py LaTeX tables and number macros for the report, generated from results/
report/main.tex           LaTeX report (structure 1-9 of the exam PDF); figures from ../results/figures/
report/tables/            generated tables (*.tex), number macros (numbers.tex), commands, environment
report/interpretation/    one file per discussion section, written by the student
report/references.bib     bibliography
LLM_USAGE_RECORD.md       generative-AI usage log
```

## Report

`report/main.tex` follows the required report structure (sections 1-9). Its descriptive text is factual;
every number in it comes from `report/tables/numbers.tex` or a generated table, both written by
`python -m src.make_report_tables` from `results/tables/*.csv`, `results/models/*.json`, `data/*.json`,
`results/environment.txt`, `LLM_USAGE_RECORD.md` and `README.md` (no number is typed by hand). The
discussion is included with `\input{interpretation/<name>}`; the 17 files in `report/interpretation/` hold
the student's discussion text, converted from `CENG463_Interpretations.docx` (not part of the submission);
the numbers quoted there are typed by hand. The student name is set by `\newcommand{\studentname}{...}`
at the top of `main.tex`. After changing results, the README or the LLM record, rerun
`python -m src.make_report_tables` before compiling.

## Question 1 outputs

| Step | Tables (`results/tables/`) | Figures (`results/figures/`) |
|---|---|---|
| Q1a audit | `q1_audit.csv`, `q1_audit_variables.csv` | – |
| Q1b split | `q1_split_sizes.csv`, `q1_split_overlap.csv`, `q1_split_comparison.csv`, `q1_split_comparison_per_seed.csv` | `q1_split_comparison.png` |
| Q1c preprocessing | `q1_preprocessing_summary.csv`, `q1_preprocessing_steps.csv`, `q1_preprocessing_features.csv`, `q1_model_family_variants.csv` | – |
| Q1d leakage | `q1_leakage_cv_summary.csv`, `q1_leakage_cv_folds.csv`, `q1_leakage_selected_features.csv` | `q1_leakage_cv.png` |
| Q1e protocol | – | `q1_protocol_diagram.png` |

## Question 2 outputs

| Step | Tables (`results/tables/`) | Figures (`results/figures/`) |
|---|---|---|
| Q2a-b tuning | `q2_grids.csv`, `q2_cv_results_<model>.csv`, `q2_best_params.csv`, `q2_nb_representation.csv` | `q2_tuning_curves.png` |
| Q2c evaluation | `q2_val_metrics.csv`, `q2_oof_metrics.csv`, `q2_val_per_class.csv`, `q2_val_confusion_matrices.csv`, `q2_val_curves.csv`, `q2_selection.csv` | `q2_val_confusion_matrices.png`, `q2_val_roc_pr.png` |
| Q2d imbalance | `q2_imbalance_summary.csv`, `q2_imbalance_classwise.csv`, `q2_thresholds.csv`, `q2_threshold_curves.csv` | `q2_threshold_curves.png`, `q2_imbalance_classwise.png` |
| Q2e errors | `q2_misclassified_val.csv`, `q2_error_rates_by_group.csv`, `q2_error_summary.csv` | `q2_error_rates_by_group.png` |

Stored for Q4/Q5:

| File | Content |
|---|---|
| `results/models/q2_{dummy,logreg,naive_bayes,knn}.joblib` | tuned pipelines refit on the full training partition |
| `results/models/q2_logreg_balanced.joblib`, `q2_<model>_oversampled.joblib` | Q2d variants |
| `results/models/q2_best_params.json`, `q2_selection.json`, `q2_thresholds.json` | best parameters, selected model, OOF thresholds |
| `results/predictions/q2_oof_train.csv` | OOF P(>50K) and prediction per model, with fold id and raw row index |
| `results/predictions/q2_val_predictions.csv` | validation P(>50K) and prediction per model |
| `results/predictions/q2_imbalance_{oof_train,val_predictions}.csv` | same for the Q2d variants |

## Question 3 outputs

| Step | Tables (`results/tables/`) | Figures (`results/figures/`) |
|---|---|---|
| Q3a audit | `q3_split_sizes.csv`, `q3_audit.csv`, `q3_correlation_train.csv`, `q3_vif_train.csv` | `q3_target_distribution.png`, `q3_feature_outliers.png`, `q3_correlation_heatmap.png` |
| Q3b/e models | `q3_grids.csv`, `q3_cv_results_<model>.csv`, `q3_metrics.csv`, `q3_cv_folds_best.csv` | – |
| Q3c complexity | `q3_complexity_polynomial.csv`, `q3_complexity_tree_depth.csv`, `q3_learning_curves.csv` | `q3_complexity_curves.png`, `q3_learning_curves.png` |
| Q3d regularization | `q3_coefficients.csv`, `q3_coefficient_paths.csv`, `q3_correlated_pairs.csv` | `q3_regularization_cv.png`, `q3_coefficient_paths.png`, `q3_correlated_pairs.png` |
| Q3e residuals | `q3_top_residuals_val.csv`, `q3_residuals_by_cap.csv`, `q3_residuals_by_decile.csv` | `q3_pred_vs_actual_residuals.png`, `q3_residuals_by_decile.png` |
| Q3 final test | `q3_test_metrics.csv` | – |

Stored: `results/models/q3_<model>.joblib`, `results/models/q3_final_config.json` (frozen
configurations, selection rule, SHA-256 hashes), `results/models/q3_test_evaluation_log.json`,
`results/predictions/q3_val_predictions.csv`.

## Question 4 outputs

| Step | Tables (`results/tables/`) | Figures (`results/figures/`) |
|---|---|---|
| Q4a-d tuning | `q4_grids.csv`, `q4_cv_results_<model>.csv`, `q4_best_params.csv`, `q4_grid_edges.csv`, `q4_boosting_cv_curves.csv`, `q4_staged_equivalence_check.csv` | – |
| Q4b tree | `q4_tree_criterion.csv`, `q4_tree_criterion_by_depth.csv`, `q4_tree_depth3_rules.txt`, `q4_tree_depth3_leaves.csv`, `q4_tree_depth3_summary.csv` | `q4_tree_criterion.png`, `q4_tree_depth3.png` |
| Q4c forest | `q4_forest_sweeps.csv`, `q4_forest_tree_correlation.csv` | `q4_forest_sweeps.png`, `q4_forest_tree_correlation.png` |
| Q4d boosting | `q4_boosting_staged_train_val.csv` | `q4_boosting_staged.png` |
| Q4e comparison | `q4_model_comparison.csv`, `q4_feature_importance.csv`, `q4_impurity_importance_onehot.csv`, `q4_importance_rank_agreement.csv`, `q4_grouped_permutation.csv`, `q4_categorical_association.csv`, `q4_crosstabs.csv`, `q4_prediction_checks.csv`, `q4_prediction_alignment.csv` | `q4_model_comparison.png`, `q4_feature_importance.png` |

Stored for Q5: `results/models/q4_{tree,forest,adaboost,gboost}.joblib`, `results/models/q4_best_params.json`,
`results/predictions/q4_oof_train.csv` and `q4_val_predictions.csv` (P(>50K) and prediction at 0.5 for
the four tree models and the frozen Q2 Logistic Regression).

## Question 5 outputs

| Step | Tables (`results/tables/`) | Figures (`results/figures/`) |
|---|---|---|
| Q5a CV | `q5_cv_fold_scores.csv`, `q5_cv_summary.csv` | `q5_cv_boxplot.png` |
| Q5b robustness | `q5_robustness_runs.csv`, `q5_robustness_summary.csv`, `q5_robustness_mcar_mean.csv`, `q5_robustness_perturbation_check.csv` | `q5_robustness.png` |
| Q5c bootstrap | `q5_bootstrap_ci.csv`, `q5_bootstrap_distributions.csv` | `q5_bootstrap_hist.png` |
| Q5d selection | `q5_timing.csv`, `q5_mcda_raw.csv`, `q5_mcda_normalized.csv`, `q5_mcda_weights.csv`, `q5_mcda_sensitivity.csv`, `q5_mcda_dirichlet_winrates.csv` | `q5_mcda.png` |
| Q5e test (once) | `q5_test_metrics.csv`, `q5_test_per_class.csv`, `q5_test_confusion.csv`, `q5_test_bootstrap_ci_selected.csv` | `q5_test_results.png` |

Frozen selection: `results/models/q5_final_selection.json`; test log: `results/models/q5_test_evaluation_log.json`;
test predictions: `results/predictions/q5_test_predictions.csv`.

## Key settings

| Item | Value |
|---|---|
| Split | stratified, 60/20/20 (two-stage `train_test_split`, seed 42) |
| Sizes | train 29,304 · validation 9,769 · test 9,769 (total 48,842) |
| Model features | 5 numeric + 7 categorical; `fnlwgt` and `education` excluded (`DROP_FEATURES` in `src/config.py`) |
| Numeric preprocessing | `SimpleImputer(median)` → `StandardScaler` (scaled variant only) |
| Categorical preprocessing | `SimpleImputer(constant="Missing")` → `OneHotEncoder(handle_unknown="ignore")` |
| CV inside train | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Q1d model | `LogisticRegression(max_iter=5000)`, `SelectKBest(f_classif, k=20)` |
| Q2 selection metric | mean CV macro-F1 on the training partition (`refit="f1_macro"`) |
| Q2 grids | LR: C ∈ {1e-3…1e2} × class_weight ∈ {None, balanced}; GaussianNB: var_smoothing ∈ {1e-11…1e1}; BernoulliNB (in-fold `KBinsDiscretizer`): n_bins ∈ {3,5,8,12,20,30,50} × alpha ∈ {0.01…5}; k-NN: n_neighbors ∈ {5,11,21,31,51,75} × weights × p ∈ {1,2} |
| Q2 best-model rule | highest CV macro-F1 among non-dummy models; decision threshold 0.5 |
| Q2d threshold | argmax OOF macro-F1 on the training partition (grid 0.05–0.95, step 0.01), applied unchanged to validation |
| Parallelism | `n_jobs=4` for grid search and `cross_val_predict` |
| Q3 split | stratified on 10 target quantile bins, 60/20/20, seed 42: train 12,384 · validation 4,128 · test 4,128 |
| Q3 CV | `KFold(5, shuffle=True, random_state=42)` on the training partition, identical for every model |
| Q3 grids | Ridge alpha ∈ logspace(-3, 5, 33); Lasso alpha ∈ logspace(-5, 1, 31); Tree max_depth ∈ {4,6,8,10,12,15,20,None} × min_samples_leaf ∈ {1,5,10,20,50,100}; Forest (200 trees) max_depth ∈ {10,20,None} × max_features ∈ {0.2,0.33,0.5,1.0} × min_samples_leaf ∈ {1,3,10} |
| Q3 selection | lowest mean CV RMSE; frozen models trained on the training partition only |
| Q3 complexity | polynomial degree 1–4 (OLS and Ridge alpha=1); tree depth 1–25 |
| Q4 preprocessing | unscaled variant (`build_preprocessor(scale=False)`) for every tree model |
| Q4 selection | mean CV macro-F1 on the fixed Q2 folds, decision rule P(>50K) ≥ 0.5 |
| Q4 grids | DT: criterion {gini, entropy} × max_depth {4,6,8,10,12,16,None} × min_samples_leaf {1,5,20,50,100} × ccp_alpha {0,1e-4,3e-4,1e-3}; RF (200 trees): max_depth {12,20,None} × max_features {sqrt,0.2,0.4} × min_samples_leaf {1,5,10,20}; AdaBoost (stumps): learning_rate {0.5,1,1.5,2} × n_estimators {50,100,200,400,800,1600,3200}; GB (depth 3): learning_rate {0.05,0.1,0.2,0.5} × n_estimators {50,…,1600} |
| Q4 grid edges | a selected value on a grid edge is extended unless it is a natural boundary (e.g. max_depth=None, min_samples_leaf=1) or, for boosting n_estimators, the CV macro-F1 gain over the last quarter of stages is below 0.001 (`q4_grid_edges.csv`) |
| Q4 boosting search | one fit per learning rate and fold with the largest n_estimators, scored with `staged_predict_proba` (equivalence to separate fits checked) |
| Q4 timing | training time = refit of a clone on the full training partition with one core (`n_jobs=1`); inference time = median of 3 `predict_proba` calls on the validation partition |
| Q4 permutation importance | validation, raw columns, macro-F1 at 0.5, n_repeats=10, random_state=42 |
| Q5 candidates | frozen Q2 (Dummy reference, LR, Bernoulli NB, k-NN) and Q4 (DT, RF, AdaBoost, GB) models; no re-tuning; threshold 0.5; `n_jobs` ≤ 2 |
| Q5a | fold scores from stored OOF predictions on the fixed folds; SD with ddof=0 (as GridSearchCV) and ddof=1 |
| Q5b MCAR | every feature cell set to NaN with probability {0, 0.1, 0.2, 0.3, 0.5}; 5 seeds (42–46); imputation by the frozen pipelines |
| Q5b noise | numeric features + N(0, (k·SD_train)²), k ∈ {0, 0.1, 0.25, 0.5, 1.0}; 5 seeds; age, education-num, hours-per-week clipped to the training min–max; capital-gain/loss not clipped |
| Q5c bootstrap | paired, sampling unit = example, B = 10,000, `default_rng(42)`, 95% percentile CI; validation (9,769) and OOF (29,304) predictions; GB − RF, GB − LR, GB − AdaBoost |
| Q5d criteria and weights | CV macro-F1 0.35; MCAR mean macro-F1 (rates 0–0.5) 0.20; interpretability 0.15 (LR 5, DT 5, NB 4, k-NN 3, RF 2, GB 2, AdaBoost 2); training time 0.10 and inference time 0.10 (log10 s, inverted; single core); implementation simplicity 0.10 (LR 5, DT 5, NB 4, k-NN 4, RF 4, GB 3, AdaBoost 3); min–max normalisation over the 7 candidates |
| Q5d sensitivity | each weight ×0.5 and ×1.5 then renormalised; 10,000 Dirichlet(1) weight vectors (`default_rng(42)`); performance only (CV macro-F1) |
| Q5e rule | highest weighted score with the base weights; tie → higher CV macro-F1; test bootstrap for the selected model: B = 10,000, seed 42, 95% percentile CI |

## Packaging note

Exclude `.venv/`, `data/openml_cache/` and `data/sklearn_cache/` from the submission ZIP; they are
recreated by the setup and run commands above. `CENG463_Interpretations.docx` (source of
`report/interpretation/`) is not part of the submission either.

The fitted models (`results/models/*.joblib`, 18 files, 305.4 MB in total; the Q3 Random Forest alone is
219.4 MB) are **not included in the submission ZIP** because together they exceed 100 MB. The JSON files in
`results/models/` (best parameters, selections, thresholds, frozen configurations with the SHA-256 of every
model file, test evaluation logs) and all predictions in `results/predictions/` are included. The models
are recreated by `python -m src.run_q2`, `run_q3` and `run_q4` (same seeds, grids and data). A recreated
file need not be byte-identical to the original, so the SHA-256 values in `q3_final_config.json` and
`q5_final_selection.json` document the files that were frozen and evaluated on the test sets. They can be
used to verify a copy of the original models, not a refit. The test scripts refuse a second run by design.
