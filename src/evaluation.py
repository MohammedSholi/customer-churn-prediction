"""Reusable T06 model-selection, threshold, and evaluation helpers."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def binary_metrics(y_true, probabilities, threshold=0.5, cost_fp=1, cost_fn=5):
    """Calculate positive-class (churn=1) metrics and relative error cost."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "total_error_cost": int(fp * cost_fp + fn * cost_fn),
    }


def threshold_table(y_true, probabilities, cost_fp=1, cost_fn=5):
    """Evaluate 0.00...1.00 thresholds; ties prefer recall, then precision."""
    rows = [
        binary_metrics(y_true, probabilities, i / 100, cost_fp, cost_fn)
        for i in range(101)
    ]
    table = pd.DataFrame(rows)
    minimum = table["total_error_cost"].min()
    tied = table.loc[table["total_error_cost"] == minimum]
    # Deterministic tie-break: highest recall, then highest precision, then
    # the smallest threshold. This prioritizes finding churners.
    chosen = tied.sort_values(
        ["recall", "precision", "threshold"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    return table, chosen


def pooled_model_metrics(predictions):
    """Pool one out-of-fold prediction per training record for each model."""
    rows = []
    for model, frame in predictions.groupby("model", sort=False):
        result = binary_metrics(frame["y_true"], frame["p_churn"], 0.5)
        result["model"] = model
        rows.append(result)
    return pd.DataFrame(rows)


def error_profile(frame, feature_columns):
    """Summarize observable false-positive and false-negative feature patterns."""
    errors = frame.loc[frame["y_true"] != frame["y_pred"]].copy()
    errors["error_type"] = np.where(
        errors["y_true"].eq(1), "False negative", "False positive"
    )
    summaries = []
    for error_type, group in errors.groupby("error_type"):
        row = {"error_type": error_type, "count": len(group)}
        for column in feature_columns:
            if pd.api.types.is_numeric_dtype(group[column]):
                row[f"{column}__mean"] = group[column].mean()
                row[f"{column}__median"] = group[column].median()
            else:
                row[f"{column}__top_category"] = (
                    group[column].mode(dropna=False).iloc[0]
                    if not group[column].mode(dropna=False).empty else None
                )
        summaries.append(row)
    return pd.DataFrame(summaries)
