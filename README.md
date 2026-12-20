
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
