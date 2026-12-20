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

## T02 — Classification models

- Reused T01's 2,511 training rows, 10 inputs and unchanged holdout. No holdout fitting, prediction or evaluation.
- Five-fold StratifiedGroupKFold, shuffle=True, random_state=42; shared materialized folds, identical-input groups kept together.
- Local/global row indices and training group IDs saved in results/t02_cv_folds.json.
- Six untuned pipelines: majority Dummy, KNN (k=5), GaussianNB, unrestricted DecisionTree, RandomForest (100 trees), LogisticRegression (alpha=1, l1_ratio=0, solver=auto, max_iter=1000). Seed 42 where applicable.
- T01 imputation and one-hot encoding for all; numerical StandardScaler for KNN and LogisticRegression. Every fit occurs inside a fold.
- Positive class 1; default predict rules; probability-based ROC-AUC; zero_division=0; unweighted mean ± sample SD (ddof=1).
- Environment: Python 3.14.11, sklearn 1.10.0, pandas 3.1.2, numpy 2.5.5.

| Model | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Dummy | 0.8439 ± 0.0011 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 |
| KNN | 0.9395 ± 0.0168 | 0.8309 ± 0.0854 | 0.7779 ± 0.0380 | 0.8018 ± 0.0484 | 0.9585 ± 0.0115 |
| GaussianNB | 0.7475 ± 0.0159 | 0.3736 ± 0.0141 | 0.9082 ± 0.0428 | 0.5292 ± 0.0165 | 0.8871 ± 0.0201 |
| DecisionTree | 0.9327 ± 0.0207 | 0.7821 ± 0.0766 | 0.7937 ± 0.0806 | 0.7862 ± 0.0669 | 0.8909 ± 0.0348 |
| RandomForest | 0.9442 ± 0.0245 | 0.8651 ± 0.1074 | 0.7676 ± 0.0718 | 0.8120 ± 0.0803 | 0.9773 ± 0.0130 |
| LogisticRegression | 0.9016 ± 0.0115 | 0.8735 ± 0.0818 | 0.4360 ± 0.0560 | 0.5793 ± 0.0580 | 0.9228 ± 0.0193 |

Dummy accuracy is 0.8439, yet churn recall and F1 are 0.0000 and 0.0000; ROC-AUC is 0.5000. The majority-class baseline shows why accuracy alone is misleading.
KNN: precision 0.8309, recall 0.7779, F1 0.8018, ROC-AUC 0.9585. Precision and recall describe different retention tradeoffs; no final choice is made.
GaussianNB: precision 0.3736, recall 0.9082, F1 0.5292, ROC-AUC 0.8871. Precision and recall describe different retention tradeoffs; no final choice is made.
DecisionTree: precision 0.7821, recall 0.7937, F1 0.7862, ROC-AUC 0.8909. Precision and recall describe different retention tradeoffs; no final choice is made.
RandomForest: precision 0.8651, recall 0.7676, F1 0.8120, ROC-AUC 0.9773. Precision and recall describe different retention tradeoffs; no final choice is made.
LogisticRegression: precision 0.8735, recall 0.4360, F1 0.5793, ROC-AUC 0.9228. Precision and recall describe different retention tradeoffs; no final choice is made.
GaussianNB detects many churners but its low precision implies many false alarms. Logistic regression has high precision but misses more than half of churners at its default prediction rule. KNN and the tree-based models show more balanced precision and recall on these folds. These observed tradeoffs do not establish a final model or threshold.
Fit warnings captured: 0. All six estimators completed all folds without fit warnings; no failed experiments occurred.

- Verification passed: 30 fold fits, reproducible and identical folds, group separation, fold-local imputation/encoding/scaling statistics, saved prediction-to-metric agreement, unchanged unfitted pipeline templates, no holdout predictions.
- Limitations: untuned defaults, approximate stratification under group constraints, correlated folds, unknown customer IDs and operational timestamps. GaussianNB assumptions may be unsuitable for encoded/count inputs. No final model or threshold selected; no tasks beyond T02 implemented.

## T03 — KNN from scratch

- NumPy-only scratch classifier: store arrays, direct Euclidean distance, stable full sort, uniform majority vote; vote ties choose smallest label; distance ties preserve training order.
- Manual example: distances [0,1,2,3,4,5], nearest labels [0,1,1,1,0], votes 3 versus 2; prediction 1 for both implementations. Vote-tie and distance-tie rule checks passed.
- Reused exact saved T02 five-fold StratifiedGroupKFold indices and groups; K=5, Euclidean distance, uniform voting. Both implementations receive identical arrays from T01 scaled preprocessing fitted only on fold training rows.
- Only the 2,511 saved training rows are loaded via CSV skiprows; holdout records are never materialized, fitted, predicted or evaluated.
- 2511 predictions; 2503 matches; 8 mismatches; agreement 99.681402%.
- All disagreements were investigated: exact equal-distance boundary. For example, dataset row 782 in fold 2: scratch labels [1, 0, 1, 0, 1] predict 1; library labels [1, 0, 0, 1, 0] predict 0. Different neighbor choices share boundary distance 0.2654875567632595. With binary K=5 there is no tied class vote; this is a neighbor-selection ambiguity, not an arithmetic error.

| Implementation | Pooled accuracy | Pooled F1 | Fold accuracy mean ± SD | Fold F1 mean ± SD |
| --- | --- | --- | --- | --- |
| scratch | 0.937873 | 0.794195 | 0.937871 ± 0.018674 | 0.795173 ± 0.057182 |
| library | 0.939466 | 0.800525 | 0.939468 ± 0.016819 | 0.801752 ± 0.048383 |

- Outputs: results/t03_fold_comparison.csv, t03_validation_predictions.csv, t03_metric_comparison.csv, t03_agreement.json and t03_mismatch_details.json.
- Verification passed: complete notebook execution; manual arithmetic and deterministic rules; saved-fold membership and group separation; training-only scaler/imputer statistics; saved-result consistency; all mismatches accounted for.
- Environment: Python 3.14.11, NumPy 2.5.5, pandas 3.1.2, Scikit-learn 1.10.0.
- Limitations: full distance calculation and sort per query; no fast neighbor index, probability estimates or internal imputation. Equal-distance ordering can differ from library ordering; results apply only to these folds. No tuning, controlled scaling, model selection or tasks beyond T03.
