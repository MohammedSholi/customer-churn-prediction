"""Shared T01 data loading, fixed split, and unfitted preprocessing."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Churn"
EXCLUDED_FEATURES = ["Status", "Customer Value", "Age Group"]
CATEGORICAL_FEATURES = ["Complains", "Tariff Plan"]


def load_dataset(path=None):
    """Read the unchanged UCI values, preserving original column names."""
    return pd.read_csv(path or ROOT / "data/iranian_churn.csv")


def selected_features(data):
    return data.drop(columns=[TARGET, *EXCLUDED_FEATURES])


def feature_groups(data):
    """Group identical selected inputs, regardless of their target labels."""
    return selected_features(data).groupby(
        list(selected_features(data).columns), dropna=False, sort=True
    ).ngroup().to_numpy()


def make_fixed_split(data):
    """Use the first predefined fold; never choose a fold by model results."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    return next(splitter.split(selected_features(data), data[TARGET], feature_groups(data)))


def dataset_fingerprint(data):
    return hashlib.sha256(
        data.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def load_fixed_split(data=None, path=None):
    """Return positional indices, rejecting a changed dataset or split."""
    data = load_dataset() if data is None else data
    config = json.loads(Path(path or ROOT / "data/fixed_split.json").read_text())
    if dataset_fingerprint(data) != config["dataset_sha256"]:
        raise ValueError("Dataset values, columns, or row order differ from the fixed split.")
    train, test = config["train_indices"], config["test_indices"]
    if set(train) & set(test) or sorted(train + test) != list(range(len(data))):
        raise ValueError("Invalid split coverage or overlapping indices.")
    groups = feature_groups(data)
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Feature groups overlap across the split.")
    if any(set(data.iloc[indices][TARGET]) != {0, 1} for indices in (train, test)):
        raise ValueError("Both classes must occur in both partitions.")
    if config["selected_features"] != list(selected_features(data).columns):
        raise ValueError("Feature policy differs from saved split.")
    return train, test


def build_preprocessor(scale=True):
    """Return an unfitted transformer; fit only on training data/folds.

    Binary nominal codes are one-hot encoded. Charge Amount retains its
    documented ordinal ordering. Unseen categories are safely ignored.
    """
    numeric = [
        "Call  Failure", "Subscription  Length", "Charge  Amount",
        "Seconds of Use", "Frequency of use", "Frequency of SMS",
        "Distinct Called Numbers", "Age",
    ]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
