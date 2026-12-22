
# Telecom Customer Churn Prediction

Current T06–T08 results are canonical only in `results/reconciled/`. See
**Canonical model reconciliation** below for the frozen model, reproduction
workflow and report guidance. Historical results remain preserved.

A Cost-Sensitive Machine Learning Decision Support System.

## Course Information

- University: An-Najah National University
- Department: Computer Engineering
- Course: Data Mining & Machine Learning

## Project Objective

Develop a reproducible machine learning system to predict
customer churn and support customer retention decisions.

## Dataset

Iranian Churn Dataset — UCI Machine Learning Repository.

## Installation

Use Python 3.14.11, the recorded canonical execution version. From the
repository root, create and activate a virtual environment before installing
the pinned dependencies.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Launch the application from the same activated environment:

```bash
python -m streamlit run app/app.py
```

The committed model and configuration are loaded directly; no training or
notebook execution is required to launch the app. See the canonical environment
and native-build portability limitations below.

## Final academic submission

- [Final technical report (PDF)](docs/ML_Technical_Report.pdf): 10 pages,
  including individual contributions (section 9.2) and AI-assistance disclosure
  (References and disclosure, page 10).
- [Experiment log](docs/experiment_log.md): completed tasks, actual results,
  unsuccessful configurations, warnings and reconciliation limitations.
- Use `results/reconciled/` for canonical T06-T08 evaluation and robustness
  findings; historical artifacts remain available separately for transparency.

## Project Structure

- data/: Dataset and data dictionary
- notebooks/: Experiments and evaluation
- src/: Machine learning implementation
- app/: Streamlit application
- results/: Experiment results and plots
- docs/: Technical report and documentation

## Reproduce T01

From the repository root, activate the virtual environment, install
`requirements.txt`, and select that Python environment as the VS Code notebook
kernel. Open `notebooks/01_data_preparation.ipynb` and choose **Run All**.
Run from either the repository root or `notebooks/`. Internet access is needed
for the required `fetch_ucirepo(id=563)` source download.

The executed notebook preserves the source in `data/iranian_churn.csv`, documents
all variables in `data/data_dictionary.md`, saves audit figures in `results/`,
and records actual findings in `docs/experiment_log.md`.
Dataset attribution: Iranian Churn (2020), UCI Machine Learning Repository,
[DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0.

`data/fixed_split.json` is the shared holdout definition: zero-based row positions,
seed 42, and the first fold of five-fold stratified group splitting. Keep this file
and source row order fixed. Both students should load it rather than independently
choosing a split. Re-running T01 deterministically verifies/regenerates it.

```python
from src.preprocessing import load_dataset, load_fixed_split
from src.preprocessing import selected_features, build_preprocessor

data = load_dataset()
train_indices, holdout_indices = load_fixed_split(data)
X_train = selected_features(data).iloc[train_indices]
preprocessor = build_preprocessor(scale=True)  # False keeps numerical units
X_train_prepared = preprocessor.fit_transform(X_train)
```

For later cross-validation, put `build_preprocessor(...)` inside the model's
Scikit-learn Pipeline so it fits only on each training fold. Reserve the holdout
for the eventual final evaluation. T01 trains no classifier and performs no
holdout transformation or evaluation. Duplicate customers cannot be identified
without customer IDs; identical selected feature vectors are grouped to limit
leakage. See the notebook for the conservative 10-feature selection policy.

For execution from a script using the installed dependencies:

```python
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path('notebooks/01_data_preparation.ipynb')
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=180, resources={
    'metadata': {'path': str(path.parent.resolve())}
}).execute()
nbformat.write(notebook, path)
```

## Reproduce T02

Open `notebooks/02_classification_models.ipynb` with the same virtual environment
and choose **Run All**, from the repository root or `notebooks/`. T02 uses the
saved T01 CSV and fixed split without downloading or changing them. Existing
dependencies are sufficient.

`src/models.py` supplies fresh pipelines for the most-frequent Dummy baseline,
KNN, GaussianNB, Decision Tree, Random Forest and Logistic Regression, plus
reusable evaluation and summary functions. KNN and Logistic Regression use
T01's scaled preprocessing; the others use its unscaled configuration.

All comparisons use the same five shuffled StratifiedGroupKFold splits (seed
42) exclusively within T01's 2,511 training rows. Identical selected feature
vectors remain grouped. `results/t02_cv_folds.json` saves local positions,
original dataset rows and shared training-local group IDs for subsequent tasks.
Reuse those saved folds rather than generating new ones for comparisons.

Outputs in `results/` include `t02_fold_scores.csv`, `t02_model_comparison.csv`,
`t02_model_comparison.png`, `t02_validation_predictions.csv`,
`t02_model_parameters.json` and `t02_fit_warnings.json`. The notebook verifies
fold separation, fold-local preprocessing and metrics recomputed from the saved
predictions. Accuracy, precision, recall, F1 and probability-based ROC-AUC are
reported as unweighted fold means and sample standard deviations (ddof=1),
with churn (1) positive and undefined positive precision/F1 assigned zero.

See `docs/experiment_log.md` for actual results and limitations. The baseline's
high accuracy with zero churn recall illustrates the class-imbalance issue.
No hyperparameters or thresholds are searched, no final model is selected,
and the 639-row holdout is never fitted, predicted or evaluated. The existing
T01 loader performs only its saved-split integrity checks before training rows
are isolated. T01 source files and holdout definition remain unchanged.

## Reproduce T03

Open `notebooks/03_knn_from_scratch.ipynb` in the existing Python environment
and choose **Run All**, from the repository root or `notebooks/`. No additional
dependencies or downloads are needed.

`src/knn_scratch.py` implements `KNNClassifierScratch(k=5)` using only NumPy.
It stores training arrays, computes Euclidean distances, sorts neighbors and
uses uniform majority voting. Equal distances preserve training order; equal
class votes choose the smallest label. The notebook includes a worked manual
example and direct checks of both tie rules.

The comparison reuses the exact T02 saved folds and group IDs and T01 scaled
preprocessing. Each fold's preprocessor is fitted only on its training rows;
both implementations receive identical transformed arrays. The CSV loader
skips all nontraining records, including holdout features and labels.

Results are saved in `results/t03_fold_comparison.csv`,
`t03_validation_predictions.csv`, `t03_metric_comparison.csv`,
`t03_agreement.json` and `t03_mismatch_details.json`. The last file records every
disagreement's neighbor rows, labels and distances. Actual verification gave
2,503 matching predictions out of 2,511 (99.6814%); all eight mismatches came
from exact ties at the fifth-neighbor boundary. The stable scratch ordering
and Scikit-learn's automatic neighbor search can choose different tied rows.
See `docs/experiment_log.md` for pooled and fold-level accuracy/F1 results.

This simple implementation fully sorts distances for every query, has no
probability output and expects finite, already-preprocessed numerical features.
No tuning, controlled scaling experiments or holdout evaluation are performed.

## Reproduce T04 and handover to Suad

T01–T04 are Mohammed's completed scope. Suad continues with T05 (tuning),
T06 (final selection/evaluation), T07 (robustness) and T08 (application).
No implementation of those later tasks is included here.

From the repository root, configure the environment using the existing pins:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select `.venv` as the VS Code notebook kernel. Open
`notebooks/04_feature_experiments.ipynb` and **Run All** from the repository root
or `notebooks/`. No extra dependencies or downloads are needed. Earlier executed
notebooks remain available; rerunning T01 is unnecessary for subsequent tasks.

T04 reuses the existing APIs in `src/preprocessing.py` and `src/models.py`.
Experiment A changes only numerical scaling in KNN(k=5). Experiment B adds
`SelectKBest(f_classif, k=6)` after scaled preprocessing inside the pipeline.
As clarified for T04, six means transformed columns, not original variables:
the 10 originals expand to 12 one-hot/numerical columns. Every fit is fold-local.
The same six columns were selected in every fold, representing five originals
because both Complains indicators were selected. All five mean metrics improved
with scaling here, while all five decreased after selection. These observations
do not define a final model, feature set or threshold.

For training-only work, load exactly the saved training rows and saved folds
without reading holdout feature values or labels (run from the repository root):

```python
import json
import numpy as np
import pandas as pd
from src.preprocessing import selected_features, feature_groups, TARGET

split = json.load(open('data/fixed_split.json', encoding='utf-8'))
cv = json.load(open('results/t02_cv_folds.json', encoding='utf-8'))
training_rows = split['train_indices']
assert training_rows == cv['training_dataset_rows']
training_set = set(training_rows)
training = pd.read_csv('data/iranian_churn.csv',
    skiprows=lambda row: row > 0 and row - 1 not in training_set)
training.index = sorted(training_rows)
training = training.loc[training_rows].reset_index(drop=True)
X, y = selected_features(training), training[TARGET]
groups = np.asarray(cv['training_group_ids'])
np.testing.assert_array_equal(groups, feature_groups(training))
folds = [(np.asarray(f['train_positions']), np.asarray(f['validation_positions']))
         for f in cv['folds']]
```

These positions index `X`/`y` in the saved T01 training order. Do not apply them
to the complete dataset or regenerate the split. The general saved dataset and
fixed-split APIs remain `load_dataset()` and `load_fixed_split()`; the latter
performs source/split integrity checks including holdout class presence.
Use the training-only approach above while the holdout is reserved.

Construct fresh preprocessing/classification pipelines using existing APIs:

```python
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from src.preprocessing import build_preprocessor
from src.models import build_model_pipelines

pipelines = build_model_pipelines()  # Six fresh, unfitted T02 pipelines
scaled_knn = pipelines['KNN']
unscaled_knn = clone(scaled_knn).set_params(
    preprocessing=build_preprocessor(scale=False))
selected_knn = Pipeline([
    ('preprocessing', build_preprocessor(scale=True)),
    ('selection', SelectKBest(f_classif, k=6)),
    ('classifier', clone(scaled_knn.named_steps['classifier'])),
])
# For each (fit, validation) in folds, fit a fresh clone only on X.iloc[fit],
# y.iloc[fit], then predict X.iloc[validation]. Never prefit transforms globally.
```

T01 retains the source CSV/dictionary/split in `data/` and audit plots in
`results/`. T02 results use `results/t02_*` (including the shared folds), and
T03 results use `results/t03_*`. T04 outputs use `results/t04_*`:

- `fold_scores.csv`, `model_comparison.csv`, `validation_predictions.csv`.
- `paired_differences.csv`, `difference_summary.csv`: alternative minus baseline.
- `selection_scores.csv`, `selected_features.json`, `selection_frequency.csv`,
  `original_variable_frequency.csv`: named column support and original mapping.
- `configuration.json`, `fit_warnings.json` and three PNG comparison/frequency plots.

Each name above has the `t04_` prefix. Means and sample SDs use the same five
folds (ddof=1). The notebook directly verifies saved metrics, control settings,
fold-local fitted state, selected names and T02 scaled baseline reproduction.
`docs/experiment_log.md` records results, worse configurations and limitations.
Existing APIs, data, splits and T01–T03 result artifacts are preserved. Holdout
records remain untouched; no final technical report is created.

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


<!-- T06-SECTION-START -->
### T06 — Final Model Evaluation

T06 evaluates the selected K-Nearest Neighbors (KNN) pipeline on the untouched holdout test set and compares the default decision threshold with the threshold selected using out-of-fold (OOF) validation predictions.

**Final model configuration**
- Classifier: KNN
- Hyperparameters: `n_neighbors=3`, `weights="distance"`
- Features: 10 selected input variables
- Preprocessing: median numeric imputation, most-frequent categorical imputation, one-hot encoding, and feature scaling
- Default threshold: `0.50`
- OOF cost-selected threshold: `0.23`

**Holdout results**

| Metric | Threshold 0.50 | Threshold 0.23 |
|---|---:|---:|
| Accuracy | 0.9593 | 0.9468 |
| Precision | 0.9140 | 0.7851 |
| Recall | 0.8252 | 0.9223 |
| F1-score | 0.8673 | 0.8482 |
| ROC-AUC | 0.9537 | 0.9537 |
| False negatives | 18 | 8 |
| False positives | 8 | 26 |
| Error cost | 98 | 66 |

The threshold of `0.23` reduces holdout error cost by approximately **32.7%** under the illustrative cost assumptions (false positive = 1, false negative = 5). It catches more churners, with lower precision and a modest reduction in F1-score.

The threshold was selected using OOF validation predictions before holdout evaluation. The holdout set was not used to select the threshold.

**Limitations**
- Error costs are hypothetical relative units, not measured business costs.
- KNN prediction scores are uncalibrated and should not be interpreted as reliable real-world churn probabilities.
- Results are based on one holdout split; further validation on new data is recommended.

T06 artifacts are saved under `results/` with the `t06_` prefix.
<!-- T06-SECTION-END -->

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

## Historical T08 implementation and artifact investigation (superseded by reconciliation)

From the repository root on Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Create `.venv` first with `python -m venv .venv` if needed. Alternatively run
`.venv\Scripts\python.exe -m streamlit run app/app.py` without activation.
Open the local URL printed by Streamlit. Paths resolve relative to `app/app.py`,
so launching with an absolute script path from another directory also works.

The app uses these repository artifacts, now including the fitted binary:

- `results/t06_final_pipeline.joblib`.
- `results/t06_model_config.json` and `results/t06_frozen_decisions.json`.
- `results/t08_artifact_verification.json` (recreation provenance/discrepancies).
- `results/t06_holdout_comparison.csv` and `results/t07_robustness_metrics.csv`
  for historical information only; prediction never reads the source dataset.

Use the pinned NumPy, pandas, Scikit-learn and joblib versions; incompatible
versions or model/schema mismatches produce an understandable startup error.
The recreated binary was produced using Python 3.14.11, while the original T06
configuration records Python 3.13.3. Original configuration/results are preserved.
Only load the repository's trusted model artifact.

Enter all ten original retained inputs: call failures, complaints, subscription
months, charge code, call seconds, call count, SMS count, distinct called
numbers, tariff plan and the source age value. Counts and numeric inputs must
be nonnegative whole numbers. Category controls map the documented codes to
labels. Charge codes 0–9 are documented; source code 10 is allowed with its
meaning explicitly marked undocumented. Age units are not documented. No
undocumented upper domain limits are invented; browser number controls still
have technical integer representation limits. Excluded variables and Churn
are never requested.

Select **Predict Customer Churn** to predict. Raw int64 inputs, in exact source
column order, go directly into the saved fitted pipeline. No app code fits a
model or duplicates preprocessing. The frozen settings remain KNN with three
neighbors, distance voting, and a churn-positive decision when
`predict_proba(...)[class 1] >= 0.23`. The app shows the score, threshold and the
specified retention recommendation. Scores are uncalibrated model estimates,
not reliable real-world probabilities or guaranteed outcomes. Historical and
synthetic stress-test results do not guarantee unseen-customer performance.

### Missing-artifact investigation and unresolved consistency limitation

The original fitted T06 binary was absent from local files and every fetched
Git branch/history. No `.gitignore`, repository exclusion or global exclusion
rule blocks the path: it was omitted from the commits. No ignore-rule change
was necessary. The recreated binary is explicitly tracked so both team members
receive it after pulling; normal app startup requires no training or dataset.

With explicit authorization, the pipeline was **recreated, not recovered**, from
the exact saved T06 procedure: the fixed 2,511 training rows, T01 scaled
preprocessing, saved KNN parameters and unchanged threshold/cost assumptions.
No holdout rows were used for fitting, no tuning/model selection was repeated,
and the app itself never retrains. `src/restore_t06_model.py` documents the
one-time recreation and checks; it refuses to overwrite an existing artifact.
It is not a normal application startup step. Its parity checks read holdout
rows only after fitting and do not change any decisions.

**The recreated pipeline does not fully reproduce the historical outputs.**
At threshold 0.23, original T06 reported FP=26, FN=8, ROC-AUC=0.953702 and
illustrative cost=66; recreation gives FP=32, FN=2, ROC-AUC=0.981235 and cost=42.
Both have accuracy 0.946792, which alone would conceal these discrepancies.
Among 2,511 saved T05 tuned OOF scores, 26 differ beyond tolerance 1e-12;
these rows have third/fourth-neighbor distance ties. This is evidence of
boundary sensitivity, not proof that all final-model differences have the same
cause. Also, 13 of 108 saved T07 clean example decisions differ (examples can
repeat a customer across scenarios). The original full T06 score vector was
not committed, so exact original score parity cannot be established.

`results/t08_artifact_verification.json` retains all compared values and
mismatches; prior experimental results are unchanged. The application displays
this limitation prominently and labels T06/T07 values as historical. Predictions
match the included recreated artifact, but equivalence to Suad's original T06
pipeline remains unresolved. Recovery of that original file is still needed to
establish exact historical parity. Do not present recreation as a successful
reproduction or use its holdout results for further selection.

### Application verification

Actual browser checks covered startup, the missing-artifact error, all ten
fields, incomplete-input rejection, a valid synthetic submission and repeat
prediction consistency. Built-in Streamlit AppTest and direct calls compare
three synthetic examples against the included binary and reject missing,
negative, fractional, infinite and invalid categorical inputs. Details are
saved in `results/t08_app_verification.json`. No separate testing framework,
cloud deployment or final technical report is introduced.


## Canonical model reconciliation

Use **`results/reconciled/` for the final technical report's T06–T08 findings**.
The historical `results/t06_*`, `results/t07_*` and original notebooks remain
unchanged for transparency. They describe the original, unavailable fitted
artifact and must not be mixed with canonical robustness or application results.
The earlier T08 implementation notes above describe the pre-reconciliation state.

The current reconstructed binary is designated canonical because it follows
the original predefined T06 procedure, **not because it achieves better holdout
results**. No classifier settings, preprocessing, features, thresholds, costs
or neighbor tie rules changed. This is reconciliation on an **already examined
holdout**, not a new independent evaluation. Exact historical score reproduction
is not claimed.

One frozen binary is shared by evaluation, robustness and application code:

- Binary: `results/t06_final_pipeline.joblib` (not retrained or reserialized).
- Canonical configuration: `results/reconciled/canonical_model_config.json`.
- Shared inference-only loader: `src/canonical_model.py`.
- SHA-256: `3da7e2370e571ad81e45222d977c8c01144b42a4735674cfe0db7ca60de0b60b`.
- KNN: n_neighbors=3, weights=distance, algorithm=auto (fitted kd_tree),
  leaf_size=30, metric=minkowski, p=2, metric_params=None, n_jobs=None.
- Same ten original inputs and fitted T01 scaled imputation/one-hot pipeline;
  churn=1; inclusive decision rule score >= 0.23; illustrative FP=1, FN=5 costs.

The canonical configuration records full classifier parameters, feature order,
source/split hashes, artifact checksum, Python/dependency versions and operating
system information. Recorded execution environment: Windows AMD64, Python
3.14.11; NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, Scikit-learn 1.10.0,
joblib 1.6.0 and Streamlit 1.68.0. See the JSON for the complete OS version.

### Reproduce and verify the canonical results

Install the unchanged `requirements.txt` in the project environment as described
above. Use these notebooks in order, executing **Run All**:

1. `notebooks/06_reconciled_evaluation.ipynb`: evaluate the already fitted binary,
   save full scores, metrics, error analysis, confusion matrices and ROC plot.
2. `notebooks/07_reconciled_robustness.ipynb`: rerun the original scenarios with
   identical levels/seeds, rounding and training-range clipping; no fitting.
3. `notebooks/08_canonical_verification.ipynb`: verify all T06/T07 reference
   scores and T08 predictions, built-in Streamlit form checks, portability,
   immutable history and the artifact checksum.

The new notebooks are intentionally separate; do not rerun original historical
T06/T07 notebooks into their old output paths. They would train/write historical
artifacts. Normal reproduction and app startup never call
`src/restore_t06_model.py` or repeat model fitting, tuning or threshold selection.

For programmatic execution from the repository root:

```python
from pathlib import Path
import nbformat
from nbclient import NotebookClient

for name in ['06_reconciled_evaluation', '07_reconciled_robustness',
             '08_canonical_verification']:
    path = Path('notebooks') / (name + '.ipynb')
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=240, resources={
        'metadata': {'path': str(Path.cwd())}
    }).execute()
    nbformat.write(notebook, path)
```

Reference tables are frozen against silent replacement: reruns compare existing
inputs, indices, labels and scores at rtol=atol=1e-12. If a different machine fails
the checks, retain the references and use/investigate the recorded environment;
do not regenerate references or adjust model settings to force agreement.
The app checks the artifact checksum and a synthetic score suite at startup,
including a tied-neighbor example, without reading the original holdout dataset.
The complete notebook verification additionally checks all 639 clean raw-input
app predictions and all 7,668 clean/perturbed robustness reference scores.

Launch the canonical app from the repository root:

```powershell
.venv\Scripts\Activate.ps1
python -m streamlit run app/app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`, then use the same
`python -m streamlit run app/app.py` command. Native-build portability must pass
the saved reference checks; matching version numbers alone is insufficient.

Startup now loads the canonical configuration and shared binary. Model information
displays canonical evaluation/robustness figures and clearly states the already
examined holdout limitation. The ten input fields, validation, uncalibrated score
explanation and retention recommendations are unchanged.

### Canonical results and historical transparency

At threshold 0.23:

| Metric | Historical T06 | Canonical reconciled T06 |
| --- | ---: | ---: |
| Accuracy | 0.946792 | 0.946792 |
| Precision | 0.785124 | 0.759398 |
| Recall | 0.922330 | 0.980583 |
| F1 | 0.848214 | 0.855932 |
| ROC-AUC | 0.953702 | 0.981235 |
| False positives | 26 | 32 |
| False negatives | 8 | 2 |
| Illustrative total error cost | 66 | 42 |

Nearest-neighbor mechanism: twelve holdout records share one input vector
(subscription 37, tariff 1, source age 25, remaining inputs zero), split six/six
between target classes. Their third neighbor is tied between conflicting labels
(e.g. original zero-based training rows 401 and 918). Current inference chooses
a churn-labeled tied neighbor, yielding 0.2883144162; a tied non-churn neighbor
would yield zero. The diagnostic alternate vote accounts for the FP/FN gap and
all saved T07 clean-example differences, but its AUC 0.953629909 is still slightly
different from historical 0.953702362. It was not substituted into this model.
The original binary was never committed; native-build tie ordering is plausible,
but the exact missing historical runtime/score vector cannot be established.

Canonical outputs include:

- `t06_reference_predictions.csv`: 639 original row indices, raw inputs, true
  labels, complete scores and default/frozen-threshold predictions.
- `t06_holdout_comparison.csv`, `t06_historical_comparison.csv`, confusion/ROC
  plots, misclassified rows, error profiles and categorical error counts.
- `t07_reference_predictions.csv`: all 7,668 scenario inputs, row indices,
  labels, scores, predictions, levels and seeds; robustness metrics, transition
  summaries/examples and failure analysis retain their original experiment form.
- `app_reference_cases.csv`: synthetic portability checks, including the tied
  input, without needing source/holdout data at application startup.
- `t06_verification.json`, `t07_verification.json`, `t08_verification.json`,
  `canonical_model_config.json` and `historical_sha256.json`.

Synthetic missingness remained most damaging: at 30% missing cells canonical
F1 fell from 0.8559 to 0.6142 and illustrative cost rose from 42 to 198. Noise
and usage shifts also changed results. Full figures and seeds are in the
canonical CSVs. These synthetic stress tests do not forecast actual future
performance. Scores remain uncalibrated, and conflicting duplicate vectors,
operational timing and cross-platform tie sensitivity remain limitations.

### Targeted reproducibility safeguards

Recorded model/binary SHA-256 checks remain byte-exact. For CSV, JSON and notebook
integrity checks, `matches_recorded_checksum()` accepts the recorded bytes or
their uniform LF/CRLF representation only. Existing recorded hashes and result
files remain unchanged; values, other whitespace and encodings are not normalized.

T01–T04 use `src/experiment_log.py` to replace only their own log section,
preserving later headings, content and task markers. Repeated updates are
idempotent. The fixes were verified using temporary LF/CRLF fixtures and the
actual notebook checksum/updater calls without rerunning model experiments.
