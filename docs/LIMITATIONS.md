# Limitations & Threats to Validity

1. **Undocumented Provenance & Temporal Validity:**
   - `travel insurance.csv` contains no policy ID, observation date, currency unit, publisher name, or claim adjudication rubric (`UNKNOWN` in `docs/DATA_CARD.md`). Without timestamps, we cannot perform temporal holdout evaluation or rule out concept drift, seasonality, or policy changes over time.
2. **Exposed Archival Test Split:**
   - The original `20%` test partition (`12,665` rows, `185` claims) was previously inspected and reported in `README.md`, `report/main.tex`, and `claim_results/metrics.csv`. It is treated strictly as an **exposed / archival** reference, not a pristine blind holdout. All primary model comparisons rely on nested grouped CV within the `50,661`-row development set.
3. **Repeated & Conflicting Profiles (Bayes Error Floor):**
   - There are `8,042` exact row duplicates beyond first occurrences and `114` conflicting-label predictor profiles (`143` without `Gender`, covering `382` rows). Even a Bayes-optimal classifier cannot achieve zero error on identical feature vectors with opposite `Claim` labels. Grouping splits by cleaned predictor profile prevents optimistic memorization leakage across folds, but exact policy independence remains `UNKNOWN`.
4. **Severe Class Imbalance & Low Positive Sample Size:**
   - Only `927` claims (`1.46%`) exist across the entire dataset (`742` in dev, `185` in archival test). This yields wide confidence intervals on positive-class precision, recall, and F1, and guarantees that even well-calibrated ranking models (`ROC-AUC ≈ 0.83`) generate substantial false positive alert volumes at F1-optimal thresholds.
5. **Ambiguous Sentinel & Reversal Values:**
   - All `984` rows with `Age > 100` take the exact value `118` (`1.02%` claim rate), strongly suggesting a placeholder code rather than genuine age. Similarly, `678` rows have negative `Net Sales` (possible cancellations/refunds), and `1,336` rows have `Commission > |Net Sales|`. Without source documentation, masking or retaining these values is a modeling assumption audited via sensitivity checks.
6. **Informative Missingness in `Gender` (Fairness & Proxy Ambiguity):**
   - `Gender` is missing in `71.23%` of rows, and claim rate differs by **5.5×** between missing (`0.64%`) and present (`3.51%`). This strongly suggests `Gender` availability is correlated with agency/product channel (MNAR or structural reporting). Including `gender_missing` improves signal but reflects data-collection process artifacts rather than individual traveler biology; raw `Gender` (`M`/`F`) raises fairness considerations and is never used as a causal justification.
7. **Non-Causal Associations & Permutation Importance:**
   - All correlations, effect sizes, ablation gains, and permutation importances are strictly predictive/associational. They do **not** establish causal mechanisms (e.g., longer duration or airline agency type increasing claim risk independent of product terms or underwriting).
8. **Clustering & Mapping Caveats:**
   - K-Means assumes roughly spherical, equal-variance clusters in standardized/one-hot Euclidean space, which poorly matches sparse binary indicators (`Destination`, `Product Name`). Hungarian accuracy is an in-sample post-hoc alignment metric, **not** supervised classifier accuracy.
9. **Computational & Library Constraints:**
   - Exact Neural Network scores vary across TensorFlow versions, hardware backends, and seeds. We mitigate this via fixed seeds, `EarlyStopping(restore_best_weights=True)`, and 3-seed finalist aggregation.
   - `3×3` nested grouped CV keeps total execution tractable on CPU while providing leak-free estimates; deeper grids or larger repetition counts (`10×5`) could further reduce variance estimates.
