"""Untuned T02 classifiers and training-only cross-validation evaluation."""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_model_pipelines():
    """Create fresh pipelines, with no fitted state or tuned parameters."""
    specifications = {
        "Dummy": (DummyClassifier(strategy="most_frequent", random_state=42), False),
        "KNN": (KNeighborsClassifier(n_neighbors=5), True),
        "GaussianNB": (GaussianNB(), False),
        "DecisionTree": (DecisionTreeClassifier(random_state=42), False),
        "RandomForest": (RandomForestClassifier(n_estimators=100, random_state=42), False),
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=42), True),
    }
    return {
        name: Pipeline([("preprocessing", build_preprocessor(scale=scale)),
                        ("classifier", estimator)])
        for name, (estimator, scale) in specifications.items()
    }


def classification_metrics(y_true, predictions, probabilities):
    """Churn (1) is positive; undefined precision/recall/F1 become zero."""
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, predictions, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, predictions, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }


def evaluate_classifiers(pipelines, X, y, groups, folds):
    """Evaluate shared positional folds and audit fitted preprocessing.

    Only pass T01 training rows. Fresh clones prevent fitted state from crossing
    folds. Return scores, validation predictions and any captured fit warnings.
    No estimator is refitted on all rows or on the holdout.
    """
    scores, predictions, warning_records = [], [], []
    validation_coverage = np.zeros(len(X), dtype=int)
    for train, validation in folds:
        assert not set(train) & set(validation)
        assert sorted(list(train) + list(validation)) == list(range(len(X)))
        assert not set(groups[train]) & set(groups[validation])
        assert set(y.iloc[train]) == set(y.iloc[validation]) == {0, 1}
        validation_coverage[validation] += 1
    assert np.all(validation_coverage == 1)

    for name, pipeline in pipelines.items():
        for fold_number, (train, validation) in enumerate(folds, start=1):
            fitted = clone(pipeline)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted.fit(X.iloc[train], y.iloc[train])
            warning_records.extend({"model": name, "fold": fold_number,
                                    "category": item.category.__name__, "message": str(item.message)}
                                   for item in caught)

            # Verify actual fitted state against this fold's training rows.
            transformer = fitted.named_steps["preprocessing"]
            numeric_columns = transformer.transformers_[0][2]
            numeric = transformer.named_transformers_["numeric"]
            np.testing.assert_allclose(numeric.named_steps["impute"].statistics_,
                                       X.iloc[train][numeric_columns].median().to_numpy())
            if "scale" in numeric.named_steps:
                scaler = numeric.named_steps["scale"]
                assert scaler.n_samples_seen_ == len(train)
                np.testing.assert_allclose(scaler.mean_, X.iloc[train][numeric_columns].mean())
            categorical = transformer.named_transformers_["categorical"]
            categorical_columns = transformer.transformers_[1][2]
            for column, categories, mode in zip(
                categorical_columns, categorical.named_steps["encode"].categories_,
                categorical.named_steps["impute"].statistics_
            ):
                np.testing.assert_array_equal(categories, np.sort(X.iloc[train][column].unique()))
                assert mode == X.iloc[train][column].mode().iloc[0]

            labels = fitted.predict(X.iloc[validation])
            positive_column = list(fitted.classes_).index(1)
            probabilities = fitted.predict_proba(X.iloc[validation])[:, positive_column]
            scores.append({"model": name, "fold": fold_number,
                           **classification_metrics(y.iloc[validation], labels, probabilities)})
            predictions.extend({"model": name, "fold": fold_number, "training_position": int(pos),
                                "y_true": int(actual), "y_pred": int(label), "p_churn": float(prob)}
                               for pos, actual, label, prob in
                               zip(validation, y.iloc[validation], labels, probabilities))
    return pd.DataFrame(scores), pd.DataFrame(predictions), warning_records


def summarize_scores(scores):
    """Report unweighted fold means and sample standard deviations (ddof=1)."""
    summary = scores.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary
