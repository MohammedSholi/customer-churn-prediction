# Experiment log

## T01 — Dataset and preprocessing

- Source: UCI Iranian Churn (2020), DOI 10.24432/C5JW3Z; CC BY 4.0.
- Original dimensions: 3150 rows, 13 inputs, one target (Churn).
- Missing values: 0; no observed values imputed or removed in the saved CSV.
- Duplicate audit: {"exact_excess": 300, "exact_participating_rows": 465, "original_conflicting_groups": 14, "original_conflicting_rows": 64, "original_repeated_groups": 162, "original_repeated_rows": 476, "selected_conflicting_groups": 22, "selected_conflicting_rows": 83, "selected_repeated_groups": 168, "selected_repeated_rows": 492}. Retain all rows; group identical selected inputs.
- Classes: {0: 2655, 1: 495}; percentages: {0: 84.286, 1: 15.714}.
- Selected inputs: ['Call  Failure', 'Complains', 'Subscription  Length', 'Charge  Amount', 'Seconds of Use', 'Frequency of use', 'Frequency of SMS', 'Distinct Called Numbers', 'Tariff Plan', 'Age'].
- Excluded: Status (possible churn proxy), Customer Value (unverified formula), Age Group (redundant demographic encoding).
- Outlier flags on training only (1.5 IQR): {'Call  Failure': 40, 'Subscription  Length': 230, 'Charge  Amount': 307, 'Seconds of Use': 177, 'Frequency of use': 109, 'Frequency of SMS': 303, 'Distinct Called Numbers': 73, 'Age': 543}. Retain all; no evidence they are erroneous.
- Split: first fold of five-fold shuffled StratifiedGroupKFold, seed 42; 2511 training / 639 holdout.
- Class counts by split: {'training': {0: 2119, 1: 392}, 'holdout': {0: 536, 1: 103}}.
- Exact indices, grouping policy and dataset fingerprint: data/fixed_split.json.
- Numerical median imputation, nominal mode imputation and one-hot encoding; optional numerical StandardScaler. Fit only on training rows/folds.
- Verification passed: CSV round trip; identical repeated split; complete disjoint indices; no feature groups crossing split; both classes in both sets; scaled/unscaled training fits; missing/unseen-category synthetic probes. Holdout not transformed or evaluated.
- Environment: Python 3.14.11, pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0.
- Data documentation discrepancy: Charge Amount includes 10 despite official endpoints 0–9; retained unchanged. Age has few representative values; units/bin definitions remain undocumented.
- Limitations: no customer IDs, unverified operational timestamps, undocumented Age units and Customer Value formula, unknown real financial costs. No models trained.
