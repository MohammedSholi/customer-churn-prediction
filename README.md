
# Telecom Customer Churn Prediction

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

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
pip install -r requirements.txt
```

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
