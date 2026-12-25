"""Automated verification suite for Travel_Insurance_CSE422.ipynb.

Extracts pure helper functions directly from the notebook (keeping the notebook
standalone and Colab-compatible) and checks:
  1. Raw CSV SHA-256 immutability and schema validation (including invalid input rejection).
  2. Deterministic cleaning and zero-denominator safety in feature engineering.
  3. Disjoint saved splits/folds and fold-isolation anti-leakage guarantees.
  4. Exact metric, Holm-Bonferroni, exact McNemar, and Hungarian accuracy invariants.
  5. Finite, internally consistent generated artifacts (results.json, data_audit.json, etc.).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "Travel_Insurance_CSE422.ipynb"
CSV_PATH = REPO_ROOT / "travel insurance.csv"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
EXPECTED_SHA256 = "949985fe11aec5fb79b3b49db8144a4789bc7d2f793e92eed14329a6f603c9bf"


@pytest.fixture(scope="session")
def nb_helpers():
    """Load notebook constants and helper definitions directly from notebook cells."""
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    ns = {}
    # Cell 1: imports + constants; Cell 2: pure helper functions
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 2, "Notebook must contain at least 2 code cells."
    exec("".join(code_cells[0]["source"]), ns)
    exec("".join(code_cells[1]["source"]), ns)
    return ns


@pytest.fixture(scope="session")
def raw_df():
    return pd.read_csv(CSV_PATH)


def test_raw_csv_sha256_immutable(nb_helpers):
    digest = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256
    assert nb_helpers["RAW_SHA256"] == EXPECTED_SHA256
    assert nb_helpers["verify_csv_sha256"](CSV_PATH, EXPECTED_SHA256) == EXPECTED_SHA256


def test_verify_csv_sha256_rejects_mismatch(nb_helpers):
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        nb_helpers["verify_csv_sha256"](CSV_PATH, "0" * 64)


def test_validate_raw_schema_accepts_real_and_rejects_bad(nb_helpers, raw_df):
    validate = nb_helpers["validate_raw_schema"]
    validate(raw_df)

    with pytest.raises(ValueError, match="Missing required columns"):
        validate(raw_df.drop(columns=["Duration"]))

    with pytest.raises(ValueError, match="empty"):
        validate(raw_df.iloc[:0])

    bad_target = raw_df.head(10).copy()
    bad_target["Claim"] = "Maybe"
    with pytest.raises(ValueError, match="Invalid Claim target"):
        validate(bad_target)

    bad_num = pd.concat([
        raw_df[raw_df["Claim"] == "No"].head(5),
        raw_df[raw_df["Claim"] == "Yes"].head(5),
    ]).copy()
    bad_num["Age"] = bad_num["Age"].astype(str)
    with pytest.raises(TypeError, match="must be numeric"):
        validate(bad_num)


def test_clean_and_feature_engineering_zero_den_safe(nb_helpers, raw_df):
    sample = raw_df.head(50).copy()
    # Force edge cases: zero/negative Duration, zero Net Sales, sentinel Age=118, missing Gender
    sample.loc[sample.index[0], "Duration"] = 0
    sample.loc[sample.index[1], "Duration"] = -5
    sample.loc[sample.index[2], "Net Sales"] = 0.0
    sample.loc[sample.index[3], "Net Sales"] = -25.0
    sample.loc[sample.index[4], "Age"] = 118
    sample.loc[sample.index[5], "Gender"] = np.nan

    build = nb_helpers["build_feature_set"]
    for level in ["F0", "F1", "F2", "F3", "F4"]:
        out = build(sample, level=level)
        assert len(out) == len(sample)
        assert "Claim" not in out.columns
        assert "Commission" in out.columns
        # Ensure deterministic repeat run
        out2 = build(sample, level=level)
        pd.testing.assert_frame_equal(out, out2)
        # Check engineered numeric columns have no infs
        num_cols = out.select_dtypes(include=[np.number]).columns
        assert np.all(~np.isinf(out[num_cols].to_numpy(dtype=float)))


def test_binary_features_unscaled_and_tree_skips_scaling(nb_helpers, raw_df):
    X = nb_helpers["build_feature_set"](raw_df.head(200), level="F1")
    num_cols, bin_cols, cat_cols = nb_helpers["split_column_types"](X)
    assert "gender_missing" in bin_cols
    assert "age_is_118" in bin_cols

    # Scaled preprocessor keeps binary columns in {0, 1}
    prep_scaled = nb_helpers["make_preprocessor"](X, scale_numeric=True, min_frequency=5)
    Xt = prep_scaled.fit_transform(X)
    n_num = len(num_cols)
    n_bin = len(bin_cols)
    bin_block = Xt[:, n_num : n_num + n_bin]
    assert set(np.unique(bin_block)).issubset({0.0, 1.0})

    # Tree preprocessor skips scaling entirely
    prep_tree = nb_helpers["make_preprocessor"](X, scale_numeric=False, min_frequency=5)
    assert "standardscaler" not in str(prep_tree).lower()


def test_fold_isolation_no_group_or_index_leakage(nb_helpers, raw_df):
    split_path = ARTIFACTS_DIR / "split_indices.json"
    if not split_path.exists():
        pytest.skip("split_indices.json not generated yet.")
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    dev_idx = np.array(splits["dev_indices"])
    arch_idx = np.array(splits["archival_test_indices"])
    assert len(set(dev_idx) & set(arch_idx)) == 0
    assert len(dev_idx) + len(arch_idx) == len(raw_df)

    # Check exact cleaned-profile group disjointness
    X_grp = nb_helpers["clean_raw_data"](raw_df, mask_invalid_duration=True, mask_age_118=True, gender_mode="drop")
    groups = pd.util.hash_pandas_object(X_grp, index=False).to_numpy()
    assert len(set(groups[dev_idx]) & set(groups[arch_idx])) == 0

    for fold in splits["outer_folds"]:
        tr_rel = np.array(fold["train_rel"])
        va_rel = np.array(fold["val_rel"])
        assert len(set(tr_rel) & set(va_rel)) == 0
        assert len(tr_rel) + len(va_rel) == len(dev_idx)
        assert len(set(groups[dev_idx[tr_rel]]) & set(groups[dev_idx[va_rel]])) == 0
        for inf in fold["inner_folds"]:
            itr = np.array(inf["train"])
            iva = np.array(inf["val"])
            assert len(set(itr) & set(iva)) == 0
            assert len(itr) + len(iva) == len(tr_rel)


def test_metric_and_stat_helpers_exact(nb_helpers):
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.05, 0.1, 0.2, 0.6, 0.4, 0.7, 0.8, 0.95])
    m = nb_helpers["compute_binary_metrics"](y, s, threshold=0.5)
    y_pred = (s >= 0.5).astype(int)
    assert m["f1_macro"] == pytest.approx(f1_score(y, y_pred, average="macro"))
    assert m["accuracy"] == pytest.approx(accuracy_score(y, y_pred))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, s))
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y)

    # Holm-Bonferroni monotonicity and bounds
    adj = nb_helpers["holm_bonferroni"]([0.01, 0.04, 0.20])
    assert adj == pytest.approx([0.03, 0.08, 0.20])

    # Exact McNemar identical predictions -> p = 1.0
    mc = nb_helpers["exact_mcnemar_test"](y, y_pred, y_pred)
    assert mc["discordant"] == 0 and mc["p_value"] == 1.0

    # Hungarian accuracy invariance to cluster label permutation
    c1 = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    c2 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    acc1, _ = nb_helpers["hungarian_accuracy"](y, c1)
    acc2, _ = nb_helpers["hungarian_accuracy"](y, c2)
    assert acc1 == 1.0 and acc2 == 1.0


def test_generated_artifacts_exist_finite_and_consistent():
    for fname in [
        "data_audit.json",
        "historical_baseline.json",
        "split_indices.json",
        "cv_results.csv",
        "oof_predictions.csv",
        "results.json",
    ]:
        assert (ARTIFACTS_DIR / fname).exists(), f"Missing artifact: {fname}"

    results = json.loads((ARTIFACTS_DIR / "results.json").read_text(encoding="utf-8"))
    audit = json.loads((ARTIFACTS_DIR / "data_audit.json").read_text(encoding="utf-8"))
    hist = json.loads((ARTIFACTS_DIR / "historical_baseline.json").read_text(encoding="utf-8"))

    # SHA-256 single source of truth
    assert results["dataset"]["sha256"] == EXPECTED_SHA256
    assert audit["sha256"] == EXPECTED_SHA256
    assert hist["dataset"]["sha256"] == EXPECTED_SHA256

    # Headline consistency with dev_oof_summary
    top = results["dev_oof_summary"][0]
    hl = results["headline"]
    assert hl["winner_model"] == top["model"]
    assert hl["winner_oof_f1_macro"] == pytest.approx(top["f1_macro"])
    assert hl["winner_oof_roc_auc"] == pytest.approx(top["roc_auc"])
    assert np.isfinite(hl["winner_oof_f1_macro"])
    assert hl["winner_oof_f1_macro_ci_low"] <= hl["winner_oof_f1_macro"] <= hl["winner_oof_f1_macro_ci_high"]

    # OOF predictions probability bounds & length
    oof = pd.read_csv(ARTIFACTS_DIR / "oof_predictions.csv")
    assert len(oof) == results["protocol"]["dev_rows"]
    assert int(oof["y_true"].sum()) == results["protocol"]["dev_claims"]
    for col in oof.columns:
        if col.startswith("score_"):
            vals = oof[col].to_numpy(dtype=float)
            assert np.all(np.isfinite(vals))
            assert vals.min() >= 0.0 and vals.max() <= 1.0

    # Key figures exist
    fig_dir = ARTIFACTS_DIR / "figures"
    for fig_name in [
        "eda_rates_and_missingness.png",
        "eda_distributions.png",
        "signal_diagnostics.png",
        "ablation_and_sensitivity.png",
        "cv_comparison_and_ci.png",
        "roc_pr_calibration.png",
        "confusion_matrices.png",
        "nn_loss_curves.png",
        "learning_curves.png",
        "permutation_importance.png",
        "kmeans_diagnostics.png",
        "kmeans_contingency.png",
    ]:
        p = fig_dir / fig_name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}"
