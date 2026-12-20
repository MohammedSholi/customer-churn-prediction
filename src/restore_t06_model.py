"""Explicit one-time recreation of the omitted T06 artifact; never called by the app.

Run from the repository root: python -m src.restore_t06_model
No search, model selection or threshold selection is performed.
"""

import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.evaluation import binary_metrics
from src.models import build_model_pipelines
from src.preprocessing import ROOT, TARGET, selected_features
from src.tuning import load_training_data


def main():
    results = ROOT / "results"
    destination = results / "t06_final_pipeline.joblib"
    if destination.exists():
        raise FileExistsError("An artifact already exists; this command will not overwrite it.")
    config = json.loads((results / "t06_model_config.json").read_text(encoding="utf-8"))
    frozen = json.loads((results / "t06_frozen_decisions.json").read_text(encoding="utf-8"))
    assert all(config[key] == value for key, value in frozen.items())
    X, y, groups, folds, metadata = load_training_data()
    assert list(X) == config["features"] and len(X) == 2511
    template = build_model_pipelines()[config["classifier"]]
    template.set_params(**{f"classifier__{key}": value for key, value in config["hyperparameters"].items()})

    # The saved T05 tuned KNN OOF scores provide a row-level numerical reference.
    previous = pd.read_csv(results / "t05_validation_predictions.csv")
    previous = previous[(previous["experiment"] == "tuned") & (previous["model"] == config["classifier"])]
    assert len(previous) == len(X)
    maximum_score_difference = 0.0
    oof_discrepancies = []
    for number, (fit, validation) in enumerate(folds, 1):
        fitted = clone(template).fit(X.iloc[fit], y.iloc[fit])
        reference = previous[previous["fold"] == number].set_index("training_position").loc[validation]
        scores = fitted.predict_proba(X.iloc[validation])[:, list(fitted.classes_).index(1)]
        np.testing.assert_array_equal(reference["y_true"], y.iloc[validation])
        for local in np.flatnonzero(~np.isclose(scores, reference["p_churn"], rtol=1e-12, atol=1e-12)):
            transformed = fitted.named_steps["preprocessing"].transform(X.iloc[validation[local:local+1]])
            distances, neighbors = fitted.named_steps["classifier"].kneighbors(transformed, n_neighbors=4)
            oof_discrepancies.append({"fold": number, "training_position": int(validation[local]),
                "recreated_score": float(scores[local]), "saved_t05_score": float(reference.iloc[local]["p_churn"]),
                "nearest_four_distances": distances[0].tolist(),
                "nearest_four_labels": y.iloc[fit[neighbors[0]]].tolist(),
                "third_fourth_distance_tie": bool(np.isclose(distances[0, 2], distances[0, 3], rtol=1e-12, atol=1e-12))})
        maximum_score_difference = max(maximum_score_difference, float(np.max(np.abs(scores - reference["p_churn"].to_numpy()))))

    # Exactly T06: fit the selected scaled pipeline on the fixed training rows.
    pipeline = clone(template).fit(X, y)
    assert pipeline.named_steps["classifier"].n_samples_fit_ == len(X)
    split = json.loads((ROOT / "data/fixed_split.json").read_text(encoding="utf-8"))
    assert not set(split["test_indices"]) & set(metadata["training_dataset_rows"])
    # Holdout is read only for parity verification after all fitting is finished.
    holdout_positions = set(split["test_indices"])
    holdout = pd.read_csv(ROOT / "data/iranian_churn.csv",
        skiprows=lambda row: row > 0 and row - 1 not in holdout_positions)
    holdout.index = sorted(holdout_positions)
    holdout = holdout.loc[split["test_indices"]]
    probabilities = pipeline.predict_proba(selected_features(holdout))[:, list(pipeline.classes_).index(1)]
    historical = pd.read_csv(results / "t06_holdout_comparison.csv")
    holdout_discrepancies, recreated_metrics = [], []
    for _, row in historical.iterrows():
        actual = binary_metrics(holdout[TARGET], probabilities, row["threshold"],
                                config["error_costs"]["false_positive"], config["error_costs"]["false_negative"])
        recreated_metrics.append(actual)
        for metric, value in actual.items():
            if not np.isclose(value, row[metric], rtol=1e-12, atol=1e-12):
                holdout_discrepancies.append({"threshold": float(row["threshold"]), "metric": metric,
                    "recreated": float(value), "saved": float(row[metric])})

    # Saved T07 examples additionally preserve clean thresholded decisions.
    examples = pd.read_csv(results / "t07_transition_examples.csv")
    decisions = pd.Series((probabilities >= config["decision_threshold"]).astype(int), index=holdout.index)
    example_matches = decisions.loc[examples["dataset_row_position"]].to_numpy() == examples["clean_prediction"].to_numpy()
    joblib.dump(pipeline, destination)
    reloaded = joblib.load(destination)
    np.testing.assert_allclose(reloaded.predict_proba(selected_features(holdout))[:, 1], probabilities, rtol=0, atol=0)
    record = {
        "artifact_status": "recreated, not recovered",
        "root_cause": "Artifact omitted from all fetched Git branches; no applicable ignore rule and no local copy found.",
        "training_rows": len(X), "holdout_rows_used_for_training": 0,
        "threshold_unchanged": config["decision_threshold"],
        "t05_tuned_oof_rows_compared": len(previous),
        "maximum_t05_oof_score_difference": maximum_score_difference,
        "t05_oof_discrepancies": oof_discrepancies,
        "t06_holdout_metrics_match_at_both_saved_thresholds": not holdout_discrepancies,
        "t06_holdout_discrepancies": holdout_discrepancies,
        "recreated_holdout_metrics": recreated_metrics,
        "t07_saved_clean_decisions_compared": len(examples),
        "t07_saved_clean_decision_mismatches": int((~example_matches).sum()),
        "reload_scores_identical": True, "comparison_rtol": 1e-12, "comparison_atol": 1e-12,
        "limitation": "Original T06 artifact and complete per-customer score/prediction files were not committed. Full original T06 score-vector identity cannot be established from aggregate metrics alone.",
        "artifact_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "original_python_version": config["python_version"],
        "original_dependency_versions": config["dependency_versions"],
    }
    (results / "t08_artifact_verification.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
