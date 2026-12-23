# Travel Insurance Claim Prediction

**CSE422 · Artificial Intelligence Lab Project**

[Executed notebook](Travel_Insurance_CSE422.ipynb) · [Dataset](travel%20insurance.csv) · [Project report](report/main.pdf) · [LaTeX source](report/main.tex) · [Results](claim_results/metrics.csv)

Can trip and policy details help identify which travel insurance records will have a claim? Only **927 of 63,326 records** contain one. Predicting “No” every time gives 98.54% test accuracy and misses every claim. This project compares five classifiers using the F1 score for the claim class, then asks whether K-Means finds similar groups without seeing the labels.

> **Main finding**  
> Logistic regression identified **55 of 185 claims** and generated **323 false alerts**. The decision tree found 25 more claims but generated 446 more false alerts. Which tradeoff is preferable depends on the cost of a missed claim and the capacity to review alerts.

## Run in Google Colab

1. Download [the CSV](travel%20insurance.csv) and [the notebook](Travel_Insurance_CSE422.ipynb) using GitHub’s **Download raw file** button.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook** and select the notebook. A CPU runtime is sufficient.
3. Choose **Runtime → Run all**. When the file picker appears, select `travel insurance.csv`. If the file is already in the runtime’s working directory, the notebook reads it directly.
4. View the charts and tables inline. Download any regenerated files from `claim_results/` before the Colab session ends.

The notebook includes saved outputs. To inspect the results without rerunning training, open the [four-page report](report/main.pdf).

## Data and exploratory analysis

The CSV contains 10 candidate predictors and one binary target, `Claim` (Yes = 1, No = 0). There are 62,399 negative records and 927 positive records.

| Type | Fields |
| --- | --- |
| Nominal | Agency, Agency Type, Distribution Channel, Product Name, Destination, Gender |
| Integer | Duration, Age |
| Decimal | Net Sales, Commision (in value) |
| Binary target | Claim |

![Training claim rates by agency type and duration](claim_results/rates.png)

In the training data, 3.30% of airline records had a claim, compared with 0.76% of travel agency records. The rate rose from 0.54% for trips of up to seven days to 8.35% for durations of at least 366 days. Only 838 records fell in the longest group. These associations may also reflect differences in products or coverage.

[Numeric distributions](claim_results/distributions.png) · [Agency counts](claim_results/Agency%20type.csv) · [Duration counts](claim_results/Duration%20%28days%29.csv)

## How the experiment works

| Split | Records | Claims | Purpose |
| --- | ---: | ---: | --- |
| Training | 37,993 | 555 | Fit preprocessing and models, search hyperparameters |
| Validation | 12,668 | 187 | Select the neural network, thresholds and final classifier |
| Test | 12,665 | 185 | Compare predictions after selection |

- **Repeated records.** The file has 8,042 exact repeats beyond the first occurrence and no policy ID. Repeated profiles may represent separate sales. The notebook retains them and uses stratified group splits with seed 42 to keep matching predictor profiles together.
- **Cleaning.** Gender is missing in 45,107 rows, so the notebook drops it. It marks five negative durations and 984 ages above 100 as missing. The age cutoff is an assumption. Training medians replace missing values. Negative sales are retained because they may represent reversals.
- **Features.** Five nominal fields are one-hot encoded, pooling levels with fewer than 50 training observations. Four numeric fields are standardized. The full training transformation yields 90 columns.
- **Tuning.** Four classical classifiers use five-fold grouped grid search scored by ROC AUC. Each fold fits its own preprocessing. Two Keras architectures compete on validation ROC AUC. Each classifier then receives a decision threshold that maximizes validation F1 for Yes.
- **Clustering.** K-Means uses training features alone for k = 2 through 10. The best sampled silhouette was 0.596 at k = 2. The separate k = 3 comparison follows the reference project. Training claim rates turn clusters into scores after fitting, so the classification metrics for K-Means depend on this mapping.

[Grid search](claim_results/grid_search.csv) · [Validation thresholds](claim_results/validation.csv) · [Neural network loss](claim_results/loss.png) · [K-Means diagnostics](claim_results/kmeans.png) · [Cluster scores](claim_results/clusters.csv)

## Held-out results

Precision, recall and F1 refer to **Claim = Yes**. ROC AUC measures ranking across thresholds. AP is average precision. The majority baseline raises no alerts, so its precision is reported as zero.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic regression** | **96.42%** | **0.1455** | **0.2973** | **0.1954** | **0.8296** | **0.1008** |
| KNN | 96.47% | 0.0691 | 0.1135 | 0.0859 | 0.7169 | 0.0416 |
| Decision tree | 93.10% | 0.0942 | 0.4324 | 0.1547 | 0.8159 | 0.0858 |
| Gaussian Naive Bayes | 96.00% | 0.1241 | 0.2865 | 0.1732 | 0.8131 | 0.0827 |
| Neural network (Keras) | 93.81% | 0.1001 | 0.4054 | 0.1606 | 0.8286 | 0.0881 |
| K-Means (mapped) | 95.82% | 0.1161 | 0.2811 | 0.1643 | 0.7370 | 0.0496 |
| Always No | 98.54% | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0146 |

![ROC and precision–recall curves for the held-out test set](claim_results/curves.png)

**Why logistic regression?** It led validation F1 at a cutoff of 0.06988. On the test set, 55 of its 378 alerts were correct, 130 claims were missed and 12,157 non-claims were correctly identified. Its ROC AUC was close to the neural network’s. A single test split cannot establish whether that small difference will persist.

[All confusion matrices](claim_results/matrices.png) · [Full-precision metrics and counts](claim_results/metrics.csv)

## Run locally

Use Python 3.12 from the repository root. The versions in [requirements.txt](requirements.txt) reflect the saved run on a Linux CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab Travel_Insurance_CSE422.ipynb
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Run the notebook from top to bottom. TensorFlow and library versions can affect the exact scores. Rerunning replaces the charts and tables in `claim_results/`. The report text and README describe the saved run.

To rebuild the report, keep the results folder alongside `report/` and run the following with a LaTeX installation.

```bash
cd report
pdflatex main.tex
pdflatex main.tex
```

## Scope and acknowledgments

This is a course experiment. The file has no observation date for testing performance on future policies. The low precision and missed claims limit its usefulness for individual decisions.

The [flex422 project](https://github.com/shovon05/flex422) informed the model list and report structure. The results here come from the travel insurance CSV supplied for this lab. Its original publisher and redistribution license were not specified in the supplied materials.
