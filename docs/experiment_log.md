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

## T04 — Controlled feature experiments

- Same 2,511 training rows and exact T02 saved five group-aware folds (seed 42); holdout records skipped during CSV loading.
- A: identical KNN(k=5) and T01 imputation/encoding; numerical StandardScaler is the sole difference.
- B: identical scaled KNN; SelectKBest(f_classif, k=6) added inside pipeline after preprocessing, as clarified: six transformed columns, not six original variables. Shared scaled baseline reused.
- Churn positive; default predictions; zero_division=0; unweighted fold mean and sample SD (ddof=1). No tuning or final selection.

| Configuration | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- |
| unscaled_10 | 0.8324 ± 0.0123 | 0.4391 ± 0.0682 | 0.3031 ± 0.0964 | 0.3555 ± 0.0874 | 0.7807 ± 0.0316 |
| scaled_10 | 0.9395 ± 0.0168 | 0.8309 ± 0.0854 | 0.7779 ± 0.0380 | 0.8018 ± 0.0484 | 0.9585 ± 0.0115 |
| scaled_selected6 | 0.9068 ± 0.0146 | 0.7093 ± 0.0620 | 0.6934 ± 0.0702 | 0.6987 ± 0.0461 | 0.9289 ± 0.0201 |

A_scaling: scaled_10 minus unscaled_10 mean changes: accuracy +0.107115, precision +0.391769, recall +0.474808, f1 +0.446291, roc_auc +0.177756.
B_selection: scaled_selected6 minus scaled_10 mean changes: accuracy -0.032659, precision -0.121622, recall -0.084487, f1 -0.103075, roc_auc -0.029554.
Observed A_scaling: higher mean scores ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']; lower mean scores [].
Observed B_selection: higher mean scores []; lower mean scores ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'].
Selected six transformed columns correspond to [5, 5, 5, 5, 5] original-variable counts by fold. Both Complains indicators are retained here; they encode redundant information.
Possible explanation for A: large numerical ranges can dominate Euclidean distances in unscaled data; standardization changes their influence. Improvement is observed here, not guaranteed generally.
Possible explanation for B: ANOVA prioritizes individual class-mean separation and may discard complementary distance information or keep redundant indicators. These are hypotheses, not causal findings.
Captured fit warnings: 0; see results/t04_fit_warnings.json. All 15 fold fits completed successfully.

Selected transformed columns by fold:
- Fold 1: ['numeric__Seconds of Use', 'numeric__Frequency of use', 'numeric__Frequency of SMS', 'numeric__Distinct Called Numbers', 'categorical__Complains_0', 'categorical__Complains_1']; original variables: ['Complains', 'Distinct Called Numbers', 'Frequency of SMS', 'Frequency of use', 'Seconds of Use'].
- Fold 2: ['numeric__Seconds of Use', 'numeric__Frequency of use', 'numeric__Frequency of SMS', 'numeric__Distinct Called Numbers', 'categorical__Complains_0', 'categorical__Complains_1']; original variables: ['Complains', 'Distinct Called Numbers', 'Frequency of SMS', 'Frequency of use', 'Seconds of Use'].
- Fold 3: ['numeric__Seconds of Use', 'numeric__Frequency of use', 'numeric__Frequency of SMS', 'numeric__Distinct Called Numbers', 'categorical__Complains_0', 'categorical__Complains_1']; original variables: ['Complains', 'Distinct Called Numbers', 'Frequency of SMS', 'Frequency of use', 'Seconds of Use'].
- Fold 4: ['numeric__Seconds of Use', 'numeric__Frequency of use', 'numeric__Frequency of SMS', 'numeric__Distinct Called Numbers', 'categorical__Complains_0', 'categorical__Complains_1']; original variables: ['Complains', 'Distinct Called Numbers', 'Frequency of SMS', 'Frequency of use', 'Seconds of Use'].
- Fold 5: ['numeric__Seconds of Use', 'numeric__Frequency of use', 'numeric__Frequency of SMS', 'numeric__Distinct Called Numbers', 'categorical__Complains_0', 'categorical__Complains_1']; original variables: ['Complains', 'Distinct Called Numbers', 'Frequency of SMS', 'Frequency of use', 'Seconds of Use'].

Transformed-column selection frequency:
- numeric__Call  Failure: 0/5 (original: Call  Failure).
- numeric__Subscription  Length: 0/5 (original: Subscription  Length).
- numeric__Charge  Amount: 0/5 (original: Charge  Amount).
- numeric__Seconds of Use: 5/5 (original: Seconds of Use).
- numeric__Frequency of use: 5/5 (original: Frequency of use).
- numeric__Frequency of SMS: 5/5 (original: Frequency of SMS).
- numeric__Distinct Called Numbers: 5/5 (original: Distinct Called Numbers).
- numeric__Age: 0/5 (original: Age).
- categorical__Complains_0: 5/5 (original: Complains).
- categorical__Complains_1: 5/5 (original: Complains).
- categorical__Tariff Plan_1: 0/5 (original: Tariff Plan).
- categorical__Tariff Plan_2: 0/5 (original: Tariff Plan).

- Results: results/t04_* CSV/JSON artifacts and three plots; exact configurations, scores, predictions, ANOVA scores, transformed/original frequencies and paired differences retained.
- Verification passed: full notebook, identical folds and hyperparameters, fold-local fitted imputer/encoder/scaler and selection scores/support, six-column named support, all metrics recomputed from saved predictions, paired differences and frequencies verified, T02 scaled predictions reproduced, no holdout records loaded or evaluated.
- Limitations: six columns may represent fewer original variables; redundant indicators, univariate ranking, correlated folds, KNN boundary ties, unknown customer identity and operational timestamps. No final feature/model/threshold choice. Suad's T05–T08 tasks remain unimplemented.
- Environment: {'python': '3.14.11', 'numpy': '2.5.5', 'pandas': '3.1.2', 'sklearn': '1.10.0'}.

<!-- T05-SECTION-START -->
## T05 — Hyperparameter tuning

- Five existing classifiers were tuned with GridSearchCV, using positive-class F1 and the five saved T02 group-aware folds.
- All searches used complete pipelines, so imputation, encoding and scaling were fitted inside each training fold.
- Only the 2,511 T01 training records and ten retained inputs were used. Holdout records were skipped during CSV loading.
- The DummyClassifier was retained as the T02 baseline and was not tuned.
- The saved T02 F1 is shown as a historical reference. T05 does not require exact prediction-level equality with T02; same-run untuned results are the primary paired comparison.

### Best parameters

- **KNN:** `{'n_neighbors': 3, 'weights': 'distance'}`
- **GaussianNB:** `{'var_smoothing': 1e-09}`
- **DecisionTree:** `{'max_depth': 20, 'min_samples_leaf': 1}`
- **RandomForest:** `{'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 100}`
- **LogisticRegression:** `{'C': 100}`

### Untuned and tuned validation F1

| Model | Untuned F1 | Tuned F1 | Change | T02 historical F1 |
|---|---:|---:|---:|---:|
| KNN | 0.8007 ± 0.0494 | 0.8196 ± 0.0567 | 0.0189 | 0.8018 |
| GaussianNB | 0.5292 ± 0.0165 | 0.5292 ± 0.0165 | 0.0000 | 0.5292 |
| DecisionTree | 0.7862 ± 0.0669 | 0.7862 ± 0.0669 | 0.0000 | 0.7862 |
| RandomForest | 0.8116 ± 0.0818 | 0.8116 ± 0.0818 | 0.0000 | 0.8120 |
| LogisticRegression | 0.5793 ± 0.0580 | 0.5814 ± 0.0527 | 0.0022 | 0.5793 |

### Decision Tree complexity

- Lowest mean validation F1 occurred at max_depth=1 (0.5500).
- Highest mean validation F1 occurred at max_depth=15 (0.7874).
- Largest mean training-validation gap occurred at max_depth=20 (0.1804).
- Underfitting/overfitting interpretations should be based on both curves and the gap, not depth alone.

### Limitations

- The same folds are used to choose hyperparameters and report their validation scores, so tuned CV performance may be optimistic.
- Fold scores are not an independent estimate of final generalization.
- T05 does not select a production model, optimize a threshold or evaluate the holdout.
- LogisticRegression's requested C grid is retained; Scikit-learn 1.10 may emit a deprecation warning for C.

T05 outputs are saved under `results/t05_*`. T06 can reconstruct unfitted tuned pipelines from `results/t05_best_params.json` using `build_tuned_pipelines()`.

<!-- T05-SECTION-END -->

## T06 — Final Model Evaluation and Threshold Analysis

### Objective

Evaluate the selected KNN model on the holdout test set, compare the default classification threshold with the threshold selected from out-of-fold validation predictions, and freeze the final model configuration.

### Final model

- Classifier: K-Nearest Neighbors
- `n_neighbors=3`
- `weights="distance"`
- Positive class: `1` (Churn)
- Decision threshold selected from OOF validation: `0.23`

The pipeline includes median imputation for numerical variables, most-frequent imputation and one-hot encoding for categorical variables, and feature scaling.

### Threshold selection

The threshold was selected using OOF validation predictions under an illustrative cost model:

- False positive cost: 1
- False negative cost: 5

The selected threshold was `0.23`. It was frozen before evaluating the holdout set.

### Holdout evaluation

| Metric | Default 0.50 | OOF-selected 0.23 |
|---|---:|---:|
| Accuracy | 0.9593 | 0.9468 |
| Precision | 0.9140 | 0.7851 |
| Recall | 0.8252 | 0.9223 |
| F1-score | 0.8673 | 0.8482 |
| ROC-AUC | 0.9537 | 0.9537 |
| TN | 528 | 510 |
| FP | 8 | 26 |
| FN | 18 | 8 |
| TP | 85 | 95 |
| Specificity | 0.9851 | 0.9515 |
| Total error cost | 98 | 66 |

### Interpretation

The threshold of `0.23` identifies 10 additional churn cases compared with the default threshold, reducing false negatives from 18 to 8. It also increases false positives from 8 to 26.

Under the specified hypothetical cost model, total holdout error cost decreases from 98 to 66, a reduction of approximately 32.7%.

The default threshold produces higher accuracy, precision, and F1-score. The lower threshold produces higher recall and lower cost under the chosen assumptions. ROC-AUC remains unchanged because threshold adjustment changes predicted class labels, not the underlying model scores.

### Verification and limitations

- The threshold was selected using OOF validation predictions, not holdout labels.
- The holdout set was used for final evaluation only.
- Error costs are illustrative and should be replaced with business-informed estimates when available.
- `predict_proba` scores are uncalibrated model scores and should not be interpreted as reliable real-world churn probabilities.
- Results represent one holdout split and should be validated on additional data.

### Artifacts

T06 outputs use the `t06_` prefix in the `results/` directory, including holdout comparisons, threshold search, validation and holdout plots, fold scores, configuration, verification, and the final fitted pipeline.

<!-- T07-SECTION-START -->
## T07 — Robustness Experiments and Failure Analysis

- Evaluated the unchanged, fitted T06 KNN pipeline (`n_neighbors=3`, `weights=distance`) at the frozen threshold `0.23`. No model, preprocessing, or threshold fitting/tuning was performed.
- Reused the T01 fixed 639-row holdout (536 retained, 103 churned); labels were unchanged. The clean reference exactly matched the saved T06 holdout metrics.
- Error-cost assumptions remained FP=1, FN=5; these are hypothetical relative units.
- Experiment A: randomly missing 5%, 10%, 20%, and 30% of input cells, with a fresh holdout copy per scenario.
- Experiment B: Gaussian noise at 5%, 10%, and 20% of training-only sample SD on Call  Failure, Seconds of Use, Frequency of use, Frequency of SMS, Distinct Called Numbers. Values were clipped to training-observed ranges and rounded to integers.
- Experiment C: synthetic -10%, +10%, -20%, and +20% shifts on the same usage/count variables, clipped to training-observed ranges and rounded to integers. Categorical features and labels were unchanged.
- Seeds: base seed 42; missingness seeds 43–46; noise seeds 52–54; shift seeds 62–65.
- Every scenario reports accuracy, precision, recall, F1, ROC-AUC, confusion counts, and total error cost. Deltas are absolute changes from the clean reference.

### Results

| scenario | level | accuracy | precision | recall | f1 | roc_auc | total_error_cost | delta_f1 | delta_total_error_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | 0.0000 | 0.9468 | 0.7851 | 0.9223 | 0.8482 | 0.9537 | 66 | 0.0000 | 0 |
| Missingness | 0.0500 | 0.9358 | 0.7422 | 0.9223 | 0.8225 | 0.9500 | 73 | -0.0257 | 7 |
| Missingness | 0.1000 | 0.9108 | 0.6667 | 0.8932 | 0.7635 | 0.9280 | 101 | -0.0847 | 35 |
| Missingness | 0.2000 | 0.8607 | 0.5479 | 0.7767 | 0.6426 | 0.8529 | 181 | -0.2056 | 115 |
| Missingness | 0.3000 | 0.8482 | 0.5200 | 0.7573 | 0.6166 | 0.8352 | 197 | -0.2316 | 131 |
| GaussianNoise | 0.0500 | 0.9405 | 0.7642 | 0.9126 | 0.8319 | 0.9479 | 74 | -0.0164 | 8 |
| GaussianNoise | 0.1000 | 0.9358 | 0.7460 | 0.9126 | 0.8210 | 0.9466 | 77 | -0.0273 | 11 |
| GaussianNoise | 0.2000 | 0.9233 | 0.7077 | 0.8932 | 0.7897 | 0.9312 | 93 | -0.0585 | 27 |
| DistributionShift | 0.9000 | 0.9374 | 0.7603 | 0.8932 | 0.8214 | 0.9373 | 84 | -0.0268 | 18 |
| DistributionShift | 1.1000 | 0.9468 | 0.7899 | 0.9126 | 0.8468 | 0.9470 | 70 | -0.0014 | 4 |
| DistributionShift | 0.8000 | 0.9296 | 0.7417 | 0.8641 | 0.7982 | 0.9155 | 101 | -0.0500 | 35 |
| DistributionShift | 1.2000 | 0.9280 | 0.7280 | 0.8835 | 0.7982 | 0.9274 | 94 | -0.0500 | 28 |

### Prediction transitions

| scenario | clean_correct_to_perturbed_incorrect | clean_incorrect_to_perturbed_correct | delta_fp | delta_fn |
| --- | --- | --- | --- | --- |
| Missing 5% | 11 | 4 | 7 | 0 |
| Missing 10% | 34 | 11 | 20 | 3 |
| Missing 20% | 64 | 9 | 40 | 15 |
| Missing 30% | 79 | 16 | 46 | 17 |
| Gaussian noise 5% | 9 | 5 | 3 | 1 |
| Gaussian noise 10% | 11 | 4 | 6 | 1 |
| Gaussian noise 20% | 23 | 8 | 12 | 3 |
| Usage shift -10% | 11 | 5 | 3 | 3 |
| Usage shift +10% | 6 | 6 | -1 | 1 |
| Usage shift -20% | 19 | 8 | 5 | 6 |
| Usage shift +20% | 21 | 9 | 8 | 4 |

### Failure analysis and limitations

- Most damaging by F1: **Missingness** (ΔF1 -0.2316).
- Least damaging by F1: **DistributionShift** (ΔF1 -0.0014).
- Most damaging by error cost: **Missingness** (Δ cost +131).
- Least damaging by error cost: **DistributionShift** (Δ cost +4).
- Prediction-transition counts identify holdout cases that changed from correct to incorrect and vice versa. Representative rows are saved with original dataset row positions; no customer identifier is available.
- Observed metric changes do not establish causal explanations. Potential reasons such as missing usage information or altered distance relationships are hypotheses only.
- Synthetic shifts are controlled stress tests, not evidence that an actual future customer population will shift in the same way. The fixed holdout and uncalibrated KNN scores limit generalization.
- Verification confirmed unchanged source CSV, fixed split, model artifact, fitted pipeline, holdout labels, and threshold; no preprocessing refit or model retraining occurred.

### Artifacts

- `results/t07_robustness_metrics.csv`
- `results/t07_transition_summary.csv`
- `results/t07_transition_examples.csv`
- `results/t07_failure_analysis.json`
- `results/t07_verification.json`
<!-- T07-SECTION-END -->

## T08 — Application and missing T06 artifact investigation

- Implemented `app/app.py`: ten original int64 inputs, documented category controls and units, validation, form-only prediction, retention actions, score/threshold display, and historical model/robustness information. No model fitting or source dataset access occurs in the application.
- Frozen settings: KNN, n_neighbors=3, weights=distance, existing fitted scaled preprocessing, positive class 1, inclusive score >= 0.23; illustrative FP=1 and FN=5 costs unchanged.
- Root cause: `results/t06_final_pipeline.joblib` was never committed on any fetched branch. No repository/global ignore rule applies. No copy was found in the available Desktop or Downloads files. No ignore-rule change was necessary.
- Explicitly authorized recreation, not recovery: `src/restore_t06_model.py` reconstructs the exact T06 training procedure using the saved fixed 2,511 training rows and classifier settings. No holdout rows were fitted; no tuning, model selection, threshold search or robustness-based adjustment was performed. The binary is now included for both team members.
- Recreation did not reproduce all historical results. At threshold 0.23:

| Measure | Historical T06 | Recreated artifact |
| --- | ---: | ---: |
| Accuracy | 0.946792 | 0.946792 |
| Precision | 0.785124 | 0.759398 |
| Recall | 0.922330 | 0.980583 |
| F1 | 0.848214 | 0.855932 |
| ROC-AUC | 0.953702 | 0.981235 |
| FP | 26 | 32 |
| FN | 8 | 2 |
| Illustrative error cost | 66 | 42 |

- Among 2,511 saved T05 tuned OOF scores, 26 differ beyond rtol=atol=1e-12 (maximum absolute difference 0.333333). All discrepant rows have tied third/fourth neighbor distances. This indicates tie sensitivity but does not establish the cause of every final-model discrepancy. Python differs (original 3.13.3, recreation 3.14.11); pinned NumPy/pandas/Scikit-learn/joblib versions match.
- Thirteen of 108 saved T07 clean example decisions differ; examples can repeat customers. Original T06 full per-customer score files and original fitted binary are absent, so exact historical identity cannot be established. Existing T01–T07 experimental outputs/configuration were not modified.
- `results/t08_artifact_verification.json` records the recreated artifact hash, comparisons, exact discrepancies and provenance. Original parity is unresolved; the app prominently discloses recreation and separates historical metrics from performance of this binary. No settings were changed to force agreement.
- Actual browser verification: started with `python -m streamlit run app/app.py`; observed understandable missing-artifact error before recreation; verified ten fields, incomplete-form rejection, a valid synthetic submission and repeated identical result (0.0000% churn score, non-churn, threshold 0.23).
- Built-in Streamlit AppTest/direct checks: three synthetic inputs matched the included pipeline exactly, including both output classes and both tariff categories; seven missing/negative/fractional/nonfinite/invalid-category values rejected. Fitted training arrays, scaler means and binary hash remained unchanged. No separate testing framework was added.
- Saved application checks in `results/t08_app_verification.json`. README documents startup, input definitions, artifact locations, reproducible handover, score interpretation and limitations. Remaining limitations: unresolved original-artifact parity, uncalibrated scores, dataset definitions/timing/identity limitations and sensitivity to changed behavior/input quality. No final technical report or comprehensive audit was started.

## Canonical T06–T08 reconciliation

- Canonical binary is the existing code-faithful reconstruction, designated by user instruction for adherence to predefined T06 training, not superior holdout performance. No retraining, tuning or decision changes.
- Unchanged configuration: KNN n_neighbors=3, weights=distance, algorithm=auto (kd_tree), leaf_size=30, Minkowski p=2, metric_params=None, n_jobs=None; same ten inputs and fitted preprocessing; threshold 0.23; FP=1, FN=5 illustrative costs.
- Artifact SHA-256: 3da7e2370e571ad81e45222d977c8c01144b42a4735674cfe0db7ca60de0b60b. Full settings/environment/source hashes: results/reconciled/canonical_model_config.json.
- Original historical T06/T07 files and notebooks preserved byte-for-byte; inventory: results/reconciled/historical_sha256.json. T01–T05 code/artifacts untouched.
- Use results/reconciled/ for final technical report T06–T08 results. Historical results remain a separately labeled provenance record; do not mix model versions.
- Already examined holdout: this is reconciliation, not a new independent evaluation. No exact historical score reproduction is claimed.
- Historical versus canonical at 0.23: accuracy 0.946792/0.946792; precision 0.785124/0.759398; recall 0.922330/0.980583; F1 0.848214/0.855932; AUC 0.953702/0.981235; FP 26/32; FN 8/2; illustrative cost 66/42.
- Tie mechanism: a twelve-row identical-input holdout group (six per class) has equally close third-neighbor choices with conflicting labels. Current score 0.2883144162 versus alternative non-churn vote zero explains the confusion-count gap and saved T07 clean-label differences. Alternate-vote AUC 0.953629909 leaves a residual versus historical 0.953702362; no alternative votes or tie rules were applied. Original binary unavailable; exact historical native runtime not recovered.

Canonical robustness results (same original perturbation functions, levels, seeds, rounding and clipping):

| scenario | level | seed | accuracy | precision | recall | f1 | roc_auc | total_error_cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean | 0.0000 | 42 | 0.9468 | 0.7594 | 0.9806 | 0.8559 | 0.9812 | 42 |
| Missingness | 0.0500 | 43 | 0.9358 | 0.7313 | 0.9515 | 0.8270 | 0.9636 | 61 |
| Missingness | 0.1000 | 44 | 0.9139 | 0.6644 | 0.9417 | 0.7791 | 0.9507 | 79 |
| Missingness | 0.2000 | 45 | 0.8592 | 0.5436 | 0.7864 | 0.6429 | 0.8570 | 178 |
| Missingness | 0.3000 | 46 | 0.8466 | 0.5166 | 0.7573 | 0.6142 | 0.8350 | 198 |
| GaussianNoise | 0.0500 | 52 | 0.9390 | 0.7500 | 0.9320 | 0.8312 | 0.9569 | 67 |
| GaussianNoise | 0.1000 | 53 | 0.9374 | 0.7442 | 0.9320 | 0.8276 | 0.9562 | 68 |
| GaussianNoise | 0.2000 | 54 | 0.9202 | 0.6970 | 0.8932 | 0.7830 | 0.9311 | 95 |
| DistributionShift | 0.9000 | 62 | 0.9390 | 0.7424 | 0.9515 | 0.8340 | 0.9645 | 59 |
| DistributionShift | 1.1000 | 63 | 0.9468 | 0.7634 | 0.9709 | 0.8547 | 0.9747 | 46 |
| DistributionShift | 0.8000 | 64 | 0.9311 | 0.7252 | 0.9223 | 0.8120 | 0.9425 | 76 |
| DistributionShift | 1.2000 | 65 | 0.9280 | 0.7080 | 0.9417 | 0.8083 | 0.9544 | 70 |

- Executed 06_reconciled_evaluation.ipynb, 07_reconciled_robustness.ipynb and 08_canonical_verification.ipynb. Complete references: 639 T06 rows and 7,668 T07 rows, including raw inputs, true labels, scores, predictions and dataset indices.
- T08 uses src/canonical_model.py with the same canonical config and checksum-verified binary. Synthetic startup reference includes a tied input; no original source/holdout data is required for application prediction.
- Verification: all 639 clean scores match T06/T07 and T08 raw-input predictions; all scenario scores and metrics recomputed; form integration checks four synthetic cases, missing/invalid inputs, repeatability and portable startup; historical/source/model SHA checks pass; no fitting performed.
- Actual browser check confirmed canonical model notice, reconciled metrics (F1 0.8559, AUC 0.9812, cost 42), canonical 30%-missing result (F1 0.6142, cost 198), threshold/cost settings and evaluation limitations.
- Remaining limitations: uncalibrated scores, tied/conflicting vectors and cross-platform sensitivity, missing original binary, unverified timing/customer identity, synthetic rather than observed future shifts. No comprehensive audit or final technical report started.
