# Experiment Protocol

## 1. Research Questions

1. **Supervised prediction (primary):** Using trip and policy attributes available in `travel insurance.csv` (without `Claim`), how well do the five course-appropriate classifier families distinguish rare claims (`Claim = Yes`, `1.46%` prevalence) from non-claims compared with chance baselines under leakage-free nested grouped cross-validation?
2. **Feature & cleaning sensitivity (secondary):** Do missingness indicators (especially `Gender_missing` and `Age_eq_118`), domain ratios, interactions, and monotonic skew transforms improve out-of-fold primary-metric performance? How sensitive are results to masking invalid `Duration < 0` / sentinel `Age == 118` and clipping negative `Net Sales`?
3. **Unsupervised structure (clustering):** Do K-Means clusters discovered strictly without labels capture meaningful, stable structure (Experiment A), and how closely does fixed-$k$ clustering correspond to `Claim` labels (Experiment B)?

## 2. Metrics (Predeclared & Aligned)

- **Primary metric:** **Macro F1 (`f1_macro`)** computed on hard predictions `(y_pred ∈ {0, 1})`.
  - Rationale: Severe class imbalance (`67.31:1`) makes raw accuracy misleading (`most_frequent` scores `98.54%` accuracy with `0.0000` positive-class recall and `0.4963` macro F1). `f1_macro` penalizes all-negative collapse and aligns hyperparameter tuning, threshold optimization, feature ablation, sensitivity checks, and model ranking on a single metric.
- **Practical improvement threshold:** A model is considered practically stronger than chance if its outer OOF `f1_macro` exceeds the best chance baseline (`most_frequent` / `stratified` / `uniform`) by at least **`+0.020`** with a Holm-adjusted exact McNemar `p < 0.05` and non-overlapping 95% bootstrap CI lower bound above chance.
- **Secondary metrics:**
  - Positive-class (`Claim = Yes`) **Precision**, **Recall**, and **F1** (`f1_yes`) — preserves direct comparability with the historical v0 baseline.
  - **Balanced Accuracy**, **Accuracy**, confusion counts (**TN, FP, FN, TP**).
  - Threshold-free ranking: **ROC-AUC**, **Average Precision (PR-AUC / AP)**.
  - Probability quality: **Log Loss**, **Brier Score**, calibration/reliability curves.
  - Operational threshold table across candidate cutoffs.

## 3. Splitting & Anti-Leakage Strategy

- **Historical test split status:** The original `60/20/20` `StratifiedGroupKFold(seed=42)` test split (`12,665` rows, `185` claims) was previously examined and published in `README.md`, `report/main.tex`, and `claim_results/metrics.csv`. It is therefore archived in `artifacts/historical_baseline.json` as **exposed / archival**.
- **Primary evaluation split (development set):** All EDA, signal diagnostics, feature ablation, sensitivity checks, hyperparameter tuning, threshold tuning, model selection, and paired statistical comparisons run strictly inside the **development split** (`dev = train + val = 50,661` rows, `742` claims) using **3×3 nested `StratifiedGroupKFold`** grouped by cleaned predictor profile hash (keeping repeated profiles together across folds).
  - **Outer loop (3 folds):** Estimates unbiased out-of-fold (`OOF`) generalization across `50,661` dev rows.
  - **Inner loop (3 folds):** Tunes hyperparameters using `f1_macro` (threshold-free probability models tuned with `average_precision`? Wait — **NO**: to strictly align tuning, we tune using a fold-safe wrapper or `f1_macro`! Even better: for probabilistic models under 1.46% prevalence, `class_weight='balanced'` or inner-fold threshold optimization inside a custom `Scorer` lets `GridSearchCV` optimize `f1_macro` directly without leakage, OR we explicitly fit each inner candidate's threshold on inner-training/OOF probabilities and evaluate `f1_macro` on inner validation!). Let's implement **inner-CV threshold tuning strictly inside each outer training fold** so every outer fold's predictions and threshold are 100% leak-free!
  - **Saved fold indices:** Exact `dev`, `archival_test`, and nested outer/inner fold assignments are persisted to `artifacts/split_indices.json`.
- **Fold-local preprocessing:**
  - All `SimpleImputer`, `StandardScaler`, `OneHotEncoder(min_frequency=50, handle_unknown='infrequent_if_exist')`, and transforms are fitted **strictly inside each training fold** via `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
  - Binary indicator features stay `0/1` (never standardized).
  - Tree models (`DecisionTreeClassifier`) skip feature scaling.
  - **Neural Network (Keras):** Carves out an internal stratified validation slice (`15%`) from the **current outer training fold only** *before* fitting the scaler/encoder. Uses `EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)`, dynamic `input_dim`, and **3-seed** finalist evaluation (`seeds = [42, 100, 2026]`).
- **Archival test evaluation:** Evaluated **once** at the end using the dev-fitted finalist pipelines and dev-chosen thresholds purely for transparent historical comparison against `artifacts/historical_baseline.json`.

## 4. Model Scope (Course-Appropriate Families Only)

1. **Chance baselines:** `DummyClassifier(most_frequent)`, `DummyClassifier(stratified)` (5 seeds), `DummyClassifier(uniform)` (5 seeds).
2. **Logistic Regression** (`sklearn.linear_model.LogisticRegression`).
3. **K-Nearest Neighbors** (`sklearn.neighbors.KNeighborsClassifier`).
4. **Decision Tree** (`sklearn.tree.DecisionTreeClassifier`, unscaled numeric features).
5. **Gaussian Naive Bayes** (`sklearn.naive_bayes.GaussianNB`).
6. **Neural Network** (TensorFlow / Keras `Sequential` MLP with dynamic input dimension).
7. **K-Means Clustering** (unsupervised; separated into Experiment A and Experiment B).

## 5. Diagnostics, Ablation & Statistical Inference

- **Signal diagnostics (dev only):** Spearman correlation + Holm-adjusted p-values, Mann-Whitney U effect sizes (rank-biserial correlation), Chi-square / Cramér's V + Holm adjustment for categoricals, mutual information, and a **200-shuffle label-permutation test** on a fold-safe Logistic Regression pipeline.
- **Controlled feature ablation (identical outer folds):**
  - `F0`: Original 9-feature baseline (Gender dropped, `Duration < 0` and `Age > 100` masked to NaN).
  - `F1`: `F0` + explicit missingness/sentinel indicators (`gender_missing`, `age_is_118`, `duration_invalid`, `net_sales_negative`, `zero_commission`).
  - `F2`: `F1` + domain ratios (`commission_rate`, `sales_per_day`, `commission_per_day`).
  - `F3`: `F2` + key interactions (`log_duration_x_sales`, `airline_x_online`).
  - `F4`: `F3` + monotonic skew transforms (`signed_log1p(Net Sales)`, `log1p(Duration)`, `log1p(Commission)`).
- **Sensitivity checks (dev only, identical outer folds):**
  - Invalid `Duration < 0` and sentinel `Age == 118`: masked to `NaN` vs. kept raw.
  - Negative `Net Sales`: retained signed vs. clipped to `0`.
  - `Gender`: dropped vs. `gender_missing` binary indicator vs. full one-hot (`M`, `F`, `MISSING`).
- **Uncertainty & paired tests (dev OOF):**
  - Stratified bootstrap 95% confidence intervals (`B = 1000`).
  - Exact McNemar tests (with Holm correction) comparing each classifier against `most_frequent` baseline and against the top-ranked model.
- **Interpretability & error analysis:**
  - Learning curves, representative TP/FP/FN/TN error summary, and non-causal permutation importance on the top linear/tree models.

## 6. Clustering Protocol (K-Means)

- **Experiment A (natural `k`, strictly label-free):** Evaluate `k = 2..10` with `n_init = 20`, exact inertia, sampled silhouette (`sample_size = 3000`, `random_state = 42` for tractability on 50k rows), multi-seed stability (mean pairwise ARI across 5 seeds), and original-unit centroid profiles for the selected natural `k`.
- **Experiment B (label correspondence):**
  - Primary: fixed `k = n_classes = 2` (and secondary legacy reference `k = 3` matching v0).
  - Report ARI, NMI, homogeneity, completeness, contingency table, **in-sample descriptive Hungarian accuracy** (explicitly labeled as *not* classifier accuracy), and **out-of-sample dev→archival-test mapped accuracy** (cluster labels mapped solely on dev).
