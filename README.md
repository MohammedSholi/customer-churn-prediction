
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
