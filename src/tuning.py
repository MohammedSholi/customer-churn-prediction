"""T05 hyperparameter tuning using the saved T02 training-only folds."""

import json
import platform
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from src.models import METRICS, build_model_pipelines, classification_metrics
from src.preprocessing import ROOT, TARGET, feature_groups, selected_features

RESULTS = ROOT / "results"

PARAMETER_GRIDS = {
    "KNN": {
        "classifier__n_neighbors": [3, 5, 7, 9, 15, 25],
        "classifier__weights": ["uniform", "distance"],
    },
    "GaussianNB": {
        "classifier__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5],
    },
    "DecisionTree": {
        "classifier__max_depth": [1, 2, 3, 5, 10, 20, None],
        "classifier__min_samples_leaf": [1, 5, 10],
    },
    "RandomForest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, 20, None],
        "classifier__min_samples_leaf": [1, 5, 10],
    },
    "LogisticRegression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
    },
}

TREE_DEPTHS = [1, 2, 3, 5, 10, 15, 20, None]


def load_training_data():
    """Load only saved T01 training rows; never parse holdout records."""
    fold_path = RESULTS / "t02_cv_folds.json"
    split_path = ROOT / "data" / "fixed_split.json"
    data_path = ROOT / "data" / "iranian_churn.csv"

    fold_config = json.loads(fold_path.read_text(encoding="utf-8"))
    split_config = json.loads(split_path.read_text(encoding="utf-8"))

    training_rows = fold_config["training_dataset_rows"]
    if training_rows != split_config["train_indices"]:
        raise ValueError("T02 training rows do not match the saved T01 training split.")

    training_row_set = set(training_rows)
    # CSV physical line 0 is the header; physical line n maps to data row n - 1.
    training = pd.read_csv(
        data_path,
        skiprows=lambda line_number: (
            line_number > 0 and (line_number - 1) not in training_row_set
        ),
    )
    training.index = sorted(training_rows)
    training = training.loc[training_rows].reset_index(drop=True)

    X = selected_features(training)
    y = training[TARGET].astype(int)
    groups = np.asarray(fold_config["training_group_ids"], dtype=int)
    expected_features = fold_config["selected_features"]

    if X.columns.tolist() != expected_features:
        raise ValueError("Selected feature columns differ from the saved T02 configuration.")
    if len(X) != len(training_rows) or len(groups) != len(X):
        raise ValueError("Training data and saved T02 group metadata have different lengths.")
    np.testing.assert_array_equal(groups, feature_groups(training))

    folds = [
        (
            np.asarray(item["train_positions"], dtype=int),
            np.asarray(item["validation_positions"], dtype=int),
        )
        for item in fold_config["folds"]
    ]
    validate_folds(X, y, groups, folds)

    return X, y, groups, folds, fold_config


def validate_folds(X, y, groups, folds):
    """Check the saved five folds and their group/coverage constraints."""
    if len(folds) != 5:
        raise ValueError(f"Expected exactly five saved T02 folds; found {len(folds)}.")

    validation_coverage = np.zeros(len(X), dtype=int)
    for fold_number, (train_idx, validation_idx) in enumerate(folds, start=1):
        if set(train_idx) & set(validation_idx):
            raise ValueError(f"Fold {fold_number} has overlapping train/validation rows.")
        if sorted(np.concatenate([train_idx, validation_idx]).tolist()) != list(range(len(X))):
            raise ValueError(f"Fold {fold_number} does not partition all training rows.")
        if set(groups[train_idx]) & set(groups[validation_idx]):
            raise ValueError(f"Fold {fold_number} splits an identical-input group.")
        if set(y.iloc[train_idx]) != {0, 1} or set(y.iloc[validation_idx]) != {0, 1}:
            raise ValueError(f"Fold {fold_number} does not contain both target classes.")
        validation_coverage[validation_idx] += 1

    if not np.all(validation_coverage == 1):
        raise ValueError("Saved validation folds do not cover each training row exactly once.")


def run_grid_searches(X, y, folds):
    """Search the five classifiers; preprocessing remains inside each pipeline."""
    pipelines = build_model_pipelines()
    best_params = {}
    search_frames = []
    search_summaries = []

    for model_name, parameter_grid in PARAMETER_GRIDS.items():
        search = GridSearchCV(
            estimator=clone(pipelines[model_name]),
            param_grid=parameter_grid,
            scoring="f1",
            cv=folds,
            refit=False,
            return_train_score=False,
            error_score="raise",
            n_jobs=None,
        )
        search.fit(X, y)

        params = {
            key.replace("classifier__", ""): value
            for key, value in search.best_params_.items()
        }
        best_params[model_name] = params

        result = pd.DataFrame(search.cv_results_)
        result.insert(0, "model", model_name)
        search_frames.append(result)
        search_summaries.append({
            "model": model_name,
            "best_params": params,
            "best_mean_validation_f1": float(search.best_score_),
            "candidate_count": len(search.cv_results_["params"]),
        })

    search_results = pd.concat(search_frames, ignore_index=True)
    search_summary = pd.DataFrame(search_summaries)

    RESULTS.mkdir(parents=True, exist_ok=True)
    search_results.to_csv(RESULTS / "t05_search_results.csv", index=False)
    (RESULTS / "t05_best_params.json").write_text(
        json.dumps({
            "task": "T05",
            "optimization_metric": "positive-class F1",
            "cv_folds": "results/t02_cv_folds.json",
            "best_params": best_params,
            "sklearn_version": sklearn.__version__,
        }, indent=2),
        encoding="utf-8",
    )
    return best_params, search_results, search_summary


def build_tuned_pipelines(best_params=None, config_path=None):
    """Reconstruct tuned, unfitted pipelines without rerunning GridSearchCV."""
    if best_params is None:
        path = Path(config_path) if config_path else RESULTS / "t05_best_params.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        best_params = config["best_params"]

    templates = build_model_pipelines()
    tuned = {}
    for model_name, params in best_params.items():
        pipeline = clone(templates[model_name])
        pipeline.set_params(**{
            f"classifier__{parameter}": value
            for parameter, value in params.items()
        })
        tuned[model_name] = pipeline
    return tuned


def evaluate_pipelines(pipelines, X, y, folds, experiment_name):
    """Fit a fresh pipeline per fold and return validation scores/predictions."""
    score_rows = []
    prediction_rows = []
    warning_rows = []

    for model_name, pipeline in pipelines.items():
        for fold_number, (train_idx, validation_idx) in enumerate(folds, start=1):
            fitted = clone(pipeline)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted.fit(X.iloc[train_idx], y.iloc[train_idx])

            for warning in caught:
                warning_rows.append({
                    "experiment": experiment_name,
                    "model": model_name,
                    "fold": fold_number,
                    "category": warning.category.__name__,
                    "message": str(warning.message),
                })

            X_validation = X.iloc[validation_idx]
            y_validation = y.iloc[validation_idx]
            labels = fitted.predict(X_validation)
            positive_column = list(fitted.classes_).index(1)
            probabilities = fitted.predict_proba(X_validation)[:, positive_column]

            score_rows.append({
                "experiment": experiment_name,
                "model": model_name,
                "fold": fold_number,
                **classification_metrics(y_validation, labels, probabilities),
            })
            prediction_rows.extend({
                "experiment": experiment_name,
                "model": model_name,
                "fold": fold_number,
                "training_position": int(position),
                "y_true": int(actual),
                "y_pred": int(prediction),
                "p_churn": float(probability),
            } for position, actual, prediction, probability in zip(
                validation_idx, y_validation, labels, probabilities
            ))

    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(prediction_rows),
        warning_rows,
    )


def summarize_fold_scores(scores, prefix):
    """Calculate unweighted fold means and sample standard deviations."""
    summary = scores.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{prefix}_{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def compare_tuned_and_untuned(untuned_scores, tuned_scores, best_params=None):
    """Compare same-run CV results and retain T02 F1 as a historical reference."""
    untuned_summary = summarize_fold_scores(untuned_scores, "untuned")
    tuned_summary = summarize_fold_scores(tuned_scores, "tuned")
    comparison = untuned_summary.merge(tuned_summary, on="model", validate="one_to_one")

    # Keep the baseline and selected settings beside the metric comparison.
    original_parameters = {
        "KNN": {"n_neighbors": 5, "weights": "uniform"},
        "GaussianNB": {"var_smoothing": 1e-9},
        "DecisionTree": {"max_depth": None, "min_samples_leaf": 1},
        "RandomForest": {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
        "LogisticRegression": {
            "C": "Scikit-learn 1.10 default (deprecated alias); alpha=1.0"
        },
    }
    best_params = best_params or {}
    comparison["original_hyperparameters"] = comparison["model"].map(
        lambda name: json.dumps(original_parameters[name], sort_keys=True)
    )
    comparison["best_hyperparameters"] = comparison["model"].map(
        lambda name: json.dumps(best_params.get(name, {}), sort_keys=True)
    )

    t02_path = RESULTS / "t02_fold_scores.csv"
    if t02_path.exists():
        historical = pd.read_csv(t02_path)
        historical = historical[historical["model"].isin(PARAMETER_GRIDS)]
        historical_summary = historical.groupby("model")["f1"].agg(["mean", "std"])
        historical_summary.columns = ["t02_f1_mean", "t02_f1_std"]
        comparison = comparison.merge(
            historical_summary.reset_index(), on="model", how="left", validate="one_to_one"
        )
    else:
        comparison["t02_f1_mean"] = np.nan
        comparison["t02_f1_std"] = np.nan

    comparison["tuned_minus_untuned_f1"] = (
        comparison["tuned_f1_mean"] - comparison["untuned_f1_mean"]
    )
    comparison["tuned_minus_t02_f1"] = (
        comparison["tuned_f1_mean"] - comparison["t02_f1_mean"]
    )
    return comparison


def run_tree_complexity(X, y, folds):
    """Measure training and validation F1 across Decision Tree depths."""
    template = build_model_pipelines()["DecisionTree"]
    fold_rows = []

    for depth in TREE_DEPTHS:
        pipeline = clone(template).set_params(classifier__max_depth=depth)
        for fold_number, (train_idx, validation_idx) in enumerate(folds, start=1):
            fitted = clone(pipeline)
            fitted.fit(X.iloc[train_idx], y.iloc[train_idx])

            train_predictions = fitted.predict(X.iloc[train_idx])
            validation_predictions = fitted.predict(X.iloc[validation_idx])

            fold_rows.append({
                "max_depth": "None" if depth is None else str(depth),
                "fold": fold_number,
                "training_f1": f1_score(
                    y.iloc[train_idx], train_predictions, pos_label=1, zero_division=0
                ),
                "validation_f1": f1_score(
                    y.iloc[validation_idx], validation_predictions,
                    pos_label=1, zero_division=0
                ),
            })

    fold_scores = pd.DataFrame(fold_rows)
    summary = fold_scores.groupby("max_depth", sort=False).agg(
        training_f1_mean=("training_f1", "mean"),
        training_f1_std=("training_f1", "std"),
        validation_f1_mean=("validation_f1", "mean"),
        validation_f1_std=("validation_f1", "std"),
    ).reset_index()
    summary["train_validation_gap"] = (
        summary["training_f1_mean"] - summary["validation_f1_mean"]
    )
    return fold_scores, summary


def save_plots(comparison, complexity):
    """Save the two T05 figures."""
    RESULTS.mkdir(parents=True, exist_ok=True)

    labels = comparison["model"].tolist()
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, comparison["untuned_f1_mean"], width,
           yerr=comparison["untuned_f1_std"], capsize=4, label="Untuned")
    ax.bar(x + width / 2, comparison["tuned_f1_mean"], width,
           yerr=comparison["tuned_f1_std"], capsize=4, label="Tuned")
    ax.set_xticks(x, labels, rotation=15)
    ax.set_ylabel("Mean validation F1")
    ax.set_title("Tuned versus untuned classifiers")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "t05_tuned_vs_untuned.png", dpi=160)
    plt.close(fig)

    depth_labels = complexity["max_depth"].tolist()
    x_values = np.arange(len(depth_labels))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(
        x_values, complexity["training_f1_mean"],
        yerr=complexity["training_f1_std"], marker="o", capsize=4,
        label="Training F1",
    )
    ax.errorbar(
        x_values, complexity["validation_f1_mean"],
        yerr=complexity["validation_f1_std"], marker="o", capsize=4,
        label="Validation F1",
    )
    ax.set_xticks(x_values, depth_labels)
    ax.set_xlabel("Decision Tree max_depth (None = unrestricted)")
    ax.set_ylabel("Mean F1")
    ax.set_title("Decision Tree complexity and generalization gap")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "t05_tree_complexity.png", dpi=160)
    plt.close(fig)


def save_documentation(comparison, complexity, best_params):
    """Idempotently add concise, data-driven T05 notes to README and experiment log."""
    comparison_lines = [
        "| Model | Untuned F1 | Tuned F1 | Change | T02 historical F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in comparison.to_dict("records"):
        def fmt(value):
            return "n/a" if pd.isna(value) else f"{value:.4f}"
        comparison_lines.append(
            f"| {row['model']} | {fmt(row['untuned_f1_mean'])} ± "
            f"{fmt(row['untuned_f1_std'])} | {fmt(row['tuned_f1_mean'])} ± "
            f"{fmt(row['tuned_f1_std'])} | {fmt(row['tuned_minus_untuned_f1'])} | "
            f"{fmt(row['t02_f1_mean'])} |"
        )

    depth_rows = complexity.to_dict("records")
    shallow = min(depth_rows, key=lambda row: row["validation_f1_mean"])
    widest_gap = max(depth_rows, key=lambda row: row["train_validation_gap"])
    best_validation = max(depth_rows, key=lambda row: row["validation_f1_mean"])

    section = "\n".join([
        "## T05 — Hyperparameter tuning",
        "",
        "- Five existing classifiers were tuned with GridSearchCV, using positive-class F1 and the five saved T02 group-aware folds.",
        "- All searches used complete pipelines, so imputation, encoding and scaling were fitted inside each training fold.",
        "- Only the 2,511 T01 training records and ten retained inputs were used. Holdout records were skipped during CSV loading.",
        "- The DummyClassifier was retained as the T02 baseline and was not tuned.",
        "- The saved T02 F1 is shown as a historical reference. T05 does not require exact prediction-level equality with T02; same-run untuned results are the primary paired comparison.",
        "",
        "### Best parameters",
        "",
        *[f"- **{name}:** `{params}`" for name, params in best_params.items()],
        "",
        "### Untuned and tuned validation F1",
        "",
        *comparison_lines,
        "",
        "### Decision Tree complexity",
        "",
        f"- Lowest mean validation F1 occurred at max_depth={shallow['max_depth']} "
        f"({shallow['validation_f1_mean']:.4f}).",
        f"- Highest mean validation F1 occurred at max_depth={best_validation['max_depth']} "
        f"({best_validation['validation_f1_mean']:.4f}).",
        f"- Largest mean training-validation gap occurred at max_depth={widest_gap['max_depth']} "
        f"({widest_gap['train_validation_gap']:.4f}).",
        "- Underfitting/overfitting interpretations should be based on both curves and the gap, not depth alone.",
        "",
        "### Limitations",
        "",
        "- The same folds are used to choose hyperparameters and report their validation scores, so tuned CV performance may be optimistic.",
        "- Fold scores are not an independent estimate of final generalization.",
        "- T05 does not select a production model, optimize a threshold or evaluate the holdout.",
        "- LogisticRegression's requested C grid is retained; Scikit-learn 1.10 may emit a deprecation warning for C.",
        "",
        "T05 outputs are saved under `results/t05_*`. T06 can reconstruct unfitted tuned pipelines from `results/t05_best_params.json` using `build_tuned_pipelines()`.",
    ])

    marker_start = "<!-- T05-SECTION-START -->"
    marker_end = "<!-- T05-SECTION-END -->"
    marked = f"{marker_start}\n{section}\n{marker_end}"

    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    if marker_start in readme and marker_end in readme:
        before = readme.split(marker_start)[0]
        after = readme.split(marker_end, 1)[1]
        readme = before + marked + after
    else:
        readme = readme.rstrip() + "\n\n" + marked + "\n"
    readme_path.write_text(readme, encoding="utf-8")

    log_path = ROOT / "docs" / "experiment_log.md"
    log = log_path.read_text(encoding="utf-8")
    if marker_start in log and marker_end in log:
        before = log.split(marker_start)[0]
        after = log.split(marker_end, 1)[1]
        log = before + marked + after
    else:
        log = log.rstrip() + "\n\n" + marked + "\n"
    log_path.write_text(log, encoding="utf-8")


def run_t05():
    """Run the complete T05 experiment and save all results."""
    X, y, groups, folds, fold_config = load_training_data()
    templates = build_model_pipelines()
    tuned_names = list(PARAMETER_GRIDS)

    # Search is separate from the paired same-run untuned/tuned evaluation.
    best_params, search_results, search_summary = run_grid_searches(X, y, folds)
    tuned_pipelines = build_tuned_pipelines(best_params=best_params)

    untuned_scores, untuned_predictions, untuned_warnings = evaluate_pipelines(
        {name: templates[name] for name in tuned_names},
        X, y, folds, "untuned",
    )
    tuned_scores, tuned_predictions, tuned_warnings = evaluate_pipelines(
        tuned_pipelines, X, y, folds, "tuned",
    )

    complexity_folds, complexity_summary = run_tree_complexity(X, y, folds)
    comparison = compare_tuned_and_untuned(untuned_scores, tuned_scores, best_params)

    all_warnings = untuned_warnings + tuned_warnings
    all_predictions = pd.concat(
        [untuned_predictions, tuned_predictions], ignore_index=True
    )
    all_scores = pd.concat([untuned_scores, tuned_scores], ignore_index=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    untuned_scores.to_csv(RESULTS / "t05_untuned_fold_scores.csv", index=False)
    tuned_scores.to_csv(RESULTS / "t05_tuned_fold_scores.csv", index=False)
    all_scores.to_csv(RESULTS / "t05_all_fold_scores.csv", index=False)
    all_predictions.to_csv(RESULTS / "t05_validation_predictions.csv", index=False)
    comparison.to_csv(RESULTS / "t05_model_comparison.csv", index=False)
    complexity_folds.to_csv(RESULTS / "t05_complexity_fold_scores.csv", index=False)
    complexity_summary.to_csv(RESULTS / "t05_complexity_summary.csv", index=False)
    (RESULTS / "t05_fit_warnings.json").write_text(
        json.dumps(all_warnings, indent=2), encoding="utf-8"
    )

    configuration = {
        "task": "T05",
        "training_rows": len(X),
        "feature_count": X.shape[1],
        "features": X.columns.tolist(),
        "folds_source": "results/t02_cv_folds.json",
        "fold_count": len(folds),
        "random_seed": 42,
        "optimization_metric": "f1 (positive class Churn=1)",
        "refit_after_search": False,
        "holdout_records_loaded": False,
        "holdout_records_fitted": False,
        "holdout_records_predicted": False,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "search_candidates": {
            name: len(pd.DataFrame(search_results[search_results["model"] == name]))
            for name in PARAMETER_GRIDS
        },
    }
    (RESULTS / "t05_configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )

    save_plots(comparison, complexity_summary)
    save_documentation(comparison, complexity_summary, best_params)

    return {
        "best_params": best_params,
        "search_summary": search_summary,
        "untuned_scores": untuned_scores,
        "tuned_scores": tuned_scores,
        "comparison": comparison,
        "complexity_folds": complexity_folds,
        "complexity_summary": complexity_summary,
        "warnings": all_warnings,
        "configuration": configuration,
    }
