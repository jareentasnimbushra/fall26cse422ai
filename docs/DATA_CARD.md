# Data Card — `travel insurance.csv`

## 1. File Identity & Integrity

| Field | Value |
| --- | --- |
| Filename | `travel insurance.csv` |
| Size | `4,570,914` bytes |
| SHA-256 | `949985fe11aec5fb79b3b49db8144a4789bc7d2f793e92eed14329a6f603c9bf` |
| Rows | `63,326` |
| Columns | `11` (`10` candidate predictors + `1` binary target `Claim`) |
| Policy / Row ID | None (`UNKNOWN` whether repeated rows are distinct policies) |
| Observation Date / Timestamp | None (`UNKNOWN`) |

> The raw CSV is kept **immutable** on disk. The column typo `Commision (in value)` is renamed to `Commission` in memory only.

## 2. Provenance & Governance

| Attribute | Status |
| --- | --- |
| Original publisher / source system | `UNKNOWN` (supplied as course lab CSV; original publisher and collection pipeline not documented in repository materials) |
| Collection time window | `UNKNOWN` |
| Geographic / currency units | `UNKNOWN` (currency of `Net Sales` and `Commision (in value)` is unspecified; `Duration` is treated as days by convention of the existing course project) |
| Labeling rubric for `Claim` | `UNKNOWN` (exact claim adjudication threshold, reporting lag, and whether reversals are excluded or retained are undocumented) |
| License / redistribution terms | `UNKNOWN` (not specified in supplied materials) |
| Synthetic vs. real status | `UNKNOWN` (no provenance proof of either is present; the `Age == 118` spike and duplicate structure are documented as observed anomalies, not as proof of synthetic generation) |
| Sensitive attributes | `Gender` (present for 18,219 rows: `M` = 9,347, `F` = 8,872; missing for 45,107 rows) |

## 3. Schema & Observed Summary

| Raw Column | In-Memory Name | Dtype | Missing | Distinct (non-null) | Observed Range / Top Values |
| --- | --- | --- | ---: | ---: | --- |
| `Agency` | `Agency` | `object` | 0 | 16 | `EPX` (35,119), `CWT` (8,580), `C2B` (8,267), `JZI` (6,329), `SSI` (1,056) |
| `Agency Type` | `Agency Type` | `object` | 0 | 2 | `Travel Agency` (45,869), `Airlines` (17,457) |
| `Distribution Channel` | `Distribution Channel` | `object` | 0 | 2 | `Online` (62,219), `Offline` (1,107) |
| `Product Name` | `Product Name` | `object` | 0 | 26 | 3 rare levels (`<50` rows); top: `Cancellation Plan` (18,630) |
| `Duration` | `Duration` | `int64` | 0 | — | min `-2`, median `22`, q1 `9`, q3 `53`, p99 `374`, max `4,881`, skew `23.18` |
| `Destination` | `Destination` | `object` | 0 | 149 | 101 rare levels (`<50` rows); top: `SINGAPORE` (13,255) |
| `Net Sales` | `Net Sales` | `float64` | 0 | — | min `-389.0`, median `26.53`, q1 `18.0`, q3 `48.0`, p99 `252.85`, max `810.0`, skew `3.27` |
| `Commision (in value)` | `Commission` | `float64` | 0 | — | min `0.0`, median `0.0`, q1 `0.0`, q3 `11.55`, p99 `89.1`, max `283.5`, skew `4.03` |
| `Gender` | `Gender` | `object` | 45,107 (71.23%) | 2 | `M` (9,347), `F` (8,872) |
| `Age` | `Age` | `int64` | 0 | — | min `0`, median `36`, q1 `35`, q3 `43`, p99 `118`, max `118`, skew `2.99` |
| `Claim` *(target)* | `Claim` | `object` | 0 | 2 | `No` = `62,399` (98.54%), `Yes` = `927` (1.46%); ratio `67.31:1` |

## 4. Data Quality Findings

1. **Missingness & co-occurrence:** Exactly `45,107` missing cells across `45,107` incomplete rows — **all** missingness occurs in `Gender` alone (no multi-column missingness co-occurrence).
   - **Critical MNAR signal:** Rows with `Gender` missing have a `0.64%` claim rate (`288 / 45,107`), whereas rows with `Gender` present have a `3.51%` claim rate (`639 / 18,219`) — a **5.5x** difference.
2. **Invalid / suspicious values:**
   - `Duration < 0`: `5` rows (`[-2, -1, -1, -1, -1]`, `0` claims).
   - `Duration == 0`: `61` rows (`0` claims).
   - `Duration > 365`: `1,329` rows (`> 1000`: `14` rows). Retained as plausible multi-year/long-term policies; flagged in outlier summary.
   - `Age > 100`: `984` rows — **all 984 have exact value `Age == 118`** (`10` claims, `1.02%`), consistent with a sentinel/placeholder encoding rather than true centenarians.
   - `Age == 0`: `2` rows.
   - `Net Sales < 0`: `678` rows (`3` claims), `Net Sales == 0`: `1,884` rows. Retained signed because negative sales may represent reversals/refunds; tested via sensitivity check.
   - `Commission < 0`: `0` rows; `Commission == 0`: `35,217` rows; `Commission > |Net Sales|`: `1,336` rows.
3. **Duplicates & conflicting labels:**
   - Exact row duplicates beyond first occurrence: `8,042` (`12,412` rows involved).
   - Predictor-only (with `Gender`): `55,170` distinct profiles, `8,156` duplicate rows beyond first, **`114` conflicting-label profiles** (`286` rows with identical predictors but both `Claim = Yes` and `Claim = No`).
   - Predictor-only (without `Gender`): `54,513` distinct profiles, `8,813` duplicate rows beyond first, **`143` conflicting-label profiles** (`382` rows).
4. **IQR outliers (retained):** `Duration` (`5,566` high), `Age` (`1,299` low, `6,123` high), `Net Sales` (`513` low, `5,030` high), `Commission` (`7,063` high). Plausible extremes are **not** dropped.
