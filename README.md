# Travel Insurance Claim Prediction

**CSE422 · Artificial Intelligence Lab Project**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jareentasnimbushra/fall26cse422ai/blob/main/Travel_Insurance_CSE422.ipynb)

[Executed Notebook](Travel_Insurance_CSE422.ipynb) · [Project Report (PDF)](report/main.pdf) · [LaTeX Source](report/main.tex) · [Results JSON](artifacts/results.json) · [Data Card](docs/DATA_CARD.md) · [Protocol](docs/EXPERIMENT_PROTOCOL.md) · [Limitations](docs/LIMITATIONS.md) · [Improvement Audit](docs/IMPROVEMENT_AUDIT.md)

Can trip and policy attributes identify travel insurance records with a claim? Only **927 of 63,326 records (1.46%)** contain `Claim = Yes` (`67.31:1` imbalance). Predicting “No” always achieves **98.54%** accuracy and misses every claim.

> **Honest Headline Finding (Dev OOF, `3×3` nested grouped CV)**  
> The **Neural network** achieved the highest outer out-of-fold **Macro F1 = 0.5659** (95% bootstrap CI: [0.5564, 0.5763]), exceeding the best chance baseline (`0.4996`) by **+0.0663** (practical threshold: `+0.020`). A 200-shuffle label-permutation test confirms genuine ranking signal beyond chance (observed fold-0 ROC-AUC = **0.8363** vs. null mean 0.4808 ± 0.1009, `p = 0.0050`). However, overlapping confidence intervals across top classifiers (0.5659 vs. 0.5630) and low positive-class precision (11.90%; 147 TP, 1088 FP, 594 FN) show that predicting rare claims from these fields alone produces substantial false alerts.

## Dataset Summary & Provenance

| Property | Value |
| --- | --- |
| File | `travel insurance.csv` (kept immutable on disk) |
| SHA-256 | `949985fe11aec5fb79b3b49db8144a4789bc7d2f793e92eed14329a6f603c9bf` |
| Dimensions | `63,326` rows × `11` columns (`10` predictors + `Claim`) |
| Target distribution | `No` = `62,399` (98.54%), `Yes` = `927` (1.46%) |
| Provenance | `UNKNOWN` publisher, collection dates, currency units, and labeling rubric (see [docs/DATA_CARD.md](docs/DATA_CARD.md)) |
| Key data anomalies | `Gender` missing in `45,107` rows (`0.64%` claim rate vs. `3.51%` when present — 5.5× gap); all `984` rows with `Age > 100` are exact sentinel `118`; `5` negative `Duration` rows; `678` negative `Net Sales` rows; `114` conflicting-label predictor profiles (`143` without `Gender`) |

## Methodology Summary

- **Exposed archival split preserved honestly:** The original v0 test split (`12,666` rows, `186` claims) was previously inspected and archived verbatim in [artifacts/historical_baseline.json](artifacts/historical_baseline.json). All EDA, signal diagnostics, feature ablation, sensitivity checks, tuning, threshold optimization, and statistical tests run strictly inside the **`50,660`-row development split** (`741` claims).
- **Primary metric & alignment:** **Macro F1 (`f1_macro`)** is used consistently for hyperparameter tuning, inner-OOF threshold selection, ablation, sensitivity checks, and ranking.
- **Leakage-free `3×3` nested grouped CV:** Repeated predictor profiles are grouped together (`StratifiedGroupKFold`, exact indices saved to [artifacts/split_indices.json](artifacts/split_indices.json)). All preprocessing fits strictly inside each training fold; binary features remain `0/1`; Decision Tree skips scaling.
- **Neural network rigor:** Internal `15%` stratified validation slice carved from the *current training fold only* before fitting the scaler, `EarlyStopping(restore_best_weights=True)`, dynamic input dim, loss curves, and 3-seed finalist aggregation (`[42, 100, 2026]`).

## Results (Generated from `artifacts/results.json`)

### 1. Development Out-of-Fold Comparison (`3×3` Nested Grouped CV)

| Model | Default Macro F1 | Tuned Macro F1 (95% CI) | F1 (Yes) | Precision (Yes) | Recall (Yes) | Bal. Acc. | Accuracy | ROC-AUC | AP | Log Loss | Brier |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Neural network** | 0.5591 | **0.5659** [0.5564, 0.5763] | 0.1488 | 0.1190 | 0.1984 | 0.5883 | 96.68% | 0.8153 | 0.0796 | 0.0651 | 0.0139 |
| Logistic regression | 0.5616 | 0.5630 [0.5539, 0.5744] | 0.1420 | 0.1181 | 0.1781 | 0.5792 | 96.85% | 0.8078 | 0.0748 | 0.0659 | 0.0140 |
| Decision tree | 0.5275 | 0.5609 [0.5475, 0.5683] | 0.1348 | 0.1321 | 0.1377 | 0.5621 | 97.42% | 0.8036 | 0.0734 | 0.0668 | 0.0139 |
| Gaussian NB | 0.1207 | 0.5591 [0.5527, 0.5714] | 0.1359 | 0.1070 | 0.1862 | 0.5816 | 96.54% | 0.7948 | 0.0668 | 0.6550 | 0.1086 |
| KNN | 0.5270 | 0.5550 [0.5370, 0.5600] | 0.1251 | 0.1095 | 0.1457 | 0.5641 | 97.02% | 0.7403 | 0.0591 | 0.1158 | 0.0142 |
| *Most frequent* | — | 0.4963 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 98.54% | 0.5000 | 0.0146 | — | — |
| *Stratified chance* | — | 0.4996 | 0.0137 | 0.0139 | 0.0135 | 0.4996 | 97.15% | 0.4996 | 0.0146 | — | — |

![Default vs tuned Macro F1 with 95% bootstrap CIs](artifacts/figures/cv_comparison_and_ci.png)

![ROC, precision-recall, and calibration curves](artifacts/figures/roc_pr_calibration.png)

### 2. Controlled Feature Ablation & Sensitivity Checks

| Feature Set | Raw Cols | OOF Macro F1 | F1 (Yes) | ROC-AUC | AP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `F0` *(selected)* | 9 | 0.5650 | 0.1487 | 0.8177 | 0.0775 |
| `F1` | 14 | 0.5638 | 0.1441 | 0.8169 | 0.0776 |
| `F2` | 17 | 0.5617 | 0.1410 | 0.8219 | 0.0784 |
| `F3` | 19 | 0.5636 | 0.1419 | 0.8272 | 0.0795 |
| `F4` | 22 | 0.5624 | 0.1402 | 0.8274 | 0.0793 |

| Configuration | OOF Macro F1 | F1 (Yes) | ROC-AUC | AP |
| :--- | ---: | ---: | ---: | ---: |
| Primary (mask Dur<0 & Age==118, signed Sales, Gender drop) | 0.5650 | 0.1487 | 0.8177 | 0.0775 |
| Keep raw Dur<0 & Age==118 (no masking) | 0.5639 | 0.1429 | 0.8158 | 0.0777 |
| Clip negative Net Sales to 0 | 0.5658 | 0.1494 | 0.8174 | 0.0775 |
| Gender kept as one-hot (M/F/MISSING) | 0.5617 | 0.1419 | 0.8178 | 0.0772 |

> Feature set `F0` won on dev OOF Macro F1, while engineered ratios/interactions/transforms (`F3`–`F4`) modestly improved threshold-free ROC-AUC (`0.8177` → `0.8274`).

### 3. Paired Statistical Tests (Dev OOF, Exact McNemar + Holm)

| Model vs. `Most frequent` | n01 (Model Better) | n10 (Baseline Better) | Exact p | Holm-Adjusted p |
| :--- | ---: | ---: | ---: | ---: |
| Logistic regression | 132 | 986 | 4.56e-162 | 1.37e-161 |
| KNN | 108 | 878 | 1.31e-150 | 2.61e-150 |
| Decision tree | 102 | 670 | 3.14e-103 | 3.14e-103 |
| Gaussian NB | 138 | 1152 | 1.40e-199 | 7.02e-199 |
| Neural network | 147 | 1088 | 7.89e-178 | 3.16e-177 |

### 4. Unsupervised K-Means Clustering (Experiments A & B)

- **Experiment A (natural `k`, strictly label-free, `n_init = 20`, 5-seed stability):** Highest sampled silhouette (`n = 3,000`) occurs at **`k = 2`** (`silhouette = 0.5674`, mean pairwise ARI = `1.0000 ± 0.0000`).
- **Experiment B (label correspondence):**
  - `k = 2` (primary `n_classes`): ARI = `0.1048`, NMI = `0.0317`, Homogeneity = `0.0513`, Completeness = `0.0230`, in-sample descriptive Hungarian accuracy = `95.18%` *(NOT classifier accuracy)*, dev→archival-test mapped Macro F1 = `0.5491`.
  - `k = 3` (legacy v0 reference): ARI = `0.0142`, NMI = `0.0137`, in-sample descriptive Hungarian accuracy = `56.27%`.

![K-Means diagnostics](artifacts/figures/kmeans_diagnostics.png)

### 5. Historical Baseline Comparison (Exposed Archival Test Split)

| Model | New Archival Macro F1 | New F1 (Yes) | New ROC-AUC | v0 Archival F1 (Yes) | v0 Archival ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Gaussian NB | 0.5604 | 0.1400 | 0.7948 | 0.1732 | 0.8131 |
| Logistic regression | 0.5589 | 0.1339 | 0.8202 | 0.1954 | 0.8296 |
| Neural network | 0.5465 | 0.1076 | 0.8253 | 0.1606 | 0.8286 |
| KNN | 0.5395 | 0.0930 | 0.7249 | 0.0859 | 0.7169 |
| Decision tree | 0.5288 | 0.0685 | 0.8048 | 0.1547 | 0.8159 |
| Most frequent | 0.4963 | 0.0000 | 0.5000 | 0.0000 | 0.5000 |

## Repository Contents

| Path | Description |
| --- | --- |
| `Travel_Insurance_CSE422.ipynb` | Standalone, Colab-compatible executed notebook (SHA-256 check + nested CV + all diagnostics) |
| `travel insurance.csv` | Immutable raw dataset (`63,326` rows, `11` columns) |
| `artifacts/` | Single source of truth: `results.json`, `data_audit.json`, `historical_baseline.json`, `split_indices.json`, `cv_results.csv`, `oof_predictions.csv`, and 300-dpi `figures/` |
| `docs/` | `DATA_CARD.md`, `EXPERIMENT_PROTOCOL.md`, `LIMITATIONS.md`, `IMPROVEMENT_AUDIT.md` |
| `tests/test_pipeline.py` | Automated `pytest` suite verifying integrity, schema, zero-den safety, anti-leakage, metrics, and artifacts |
| `report/` | `main.tex`, auto-generated `generated_metrics.tex`, and compiled `main.pdf` |
| `claim_results/` | Original v0 baseline outputs retained for archival provenance |
| `requirements.txt` | Exact pinned tested package versions |

## Reproduce Locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 Travel_Insurance_CSE422.ipynb
pytest -v
```

To rebuild the PDF report (using `tectonic` or `pdflatex`):

```bash
cd report && tectonic main.tex
```

## Acknowledgments

Original course project structure and model list informed by [flex422](https://github.com/shovon05/flex422). Original repository credits preserved (`jareentasnimbushra/fall26cse422ai`).
