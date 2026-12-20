"""Shared inference-only loader for the reconciled T06-T08 frozen model."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RECONCILED = ROOT / "results/reconciled"


def current_environment():
    """Record the actual verification runtime, separately from the frozen one."""
    return {
        "python": platform.python_version(), "os": platform.platform(),
        "system": platform.system(), "machine": platform.machine(),
        "implementation": platform.python_implementation(),
        "dependencies": {package: importlib.metadata.version(package) for package in
                         ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "streamlit"]},
    }


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matches_recorded_checksum(path, expected):
    """Verify legacy checksums while allowing only LF/CRLF text differences.

    Keep recorded hashes unchanged. Binary artifacts always require exact bytes;
    dataset/JSON/notebook text may match either uniform newline representation.
    No values, spaces, encodings or other content are normalized.
    """
    path = Path(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() == expected:
        return True
    if path.suffix.lower() not in {".csv", ".json", ".ipynb"}:
        return False
    lf = content.replace(b"\r\n", b"\n")
    return any(hashlib.sha256(candidate).hexdigest() == expected
               for candidate in (lf, lf.replace(b"\n", b"\r\n")))


def load_canonical_model():
    """Reject an altered artifact or changed decisions; never fit any component."""
    config = json.loads((RECONCILED / "canonical_model_config.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / "results/t06_frozen_decisions.json").read_text(encoding="utf-8"))
    if any(config.get(key) != value for key, value in frozen.items()):
        raise ValueError("Canonical decisions differ from the original frozen settings.")
    path = ROOT / config["artifact_path"]
    if sha256_file(path) != config["artifact_sha256"]:
        raise ValueError("Canonical model checksum mismatch.")
    for package, expected in config["dependency_versions"].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f"Use the canonical dependency version for {package}.")
    model = joblib.load(path)
    if model.named_steps["classifier"].get_params() != config["classifier_parameters"]:
        raise ValueError("Canonical classifier parameters changed.")
    if list(model.feature_names_in_) != config["features"] or list(model.classes_) != [0, 1]:
        raise ValueError("Canonical input schema or classes changed.")
    return model, config


def check_reference_scores(model, reference):
    """Check a saved raw-input reference table; report native-build discrepancies."""
    features = list(model.feature_names_in_)
    scores = model.predict_proba(reference[features])[:, list(model.classes_).index(1)]
    np.testing.assert_allclose(scores, reference["p_churn"], rtol=1e-12, atol=1e-12)
    return scores


def save_or_verify_reference(frame, path):
    """Never silently replace an existing frozen score/input reference on rerun."""
    path = Path(path)
    if path.exists():
        previous = pd.read_csv(path)
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), previous,
                                      check_dtype=False, rtol=1e-12, atol=1e-12)
    else:
        frame.to_csv(path, index=False)
