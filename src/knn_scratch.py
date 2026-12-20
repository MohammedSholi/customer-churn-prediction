"""Simple NumPy KNN with Euclidean distance and uniform majority voting."""

import numpy as np


class KNNClassifierScratch:
    """Resolve equal distances by training order and vote ties by smallest label."""

    def __init__(self, k=5):
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = k

    def fit(self, features, labels):
        features = np.asarray(features, dtype=float)
        labels = np.asarray(labels)
        if features.ndim != 2 or features.shape[1] == 0:
            raise ValueError("Features must be a two-dimensional array with columns.")
        if labels.ndim != 1 or len(labels) != len(features):
            raise ValueError("Provide one label per training row.")
        if self.k > len(features):
            raise ValueError("k cannot exceed the number of training rows.")
        if not np.isfinite(features).all():
            raise ValueError("Features must be finite; preprocess missing values first.")
        self.training_features_ = features.copy()
        self.training_labels_ = labels.copy()
        return self

    def predict(self, features):
        if not hasattr(self, "training_features_"):
            raise ValueError("Call fit before predict.")
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.training_features_.shape[1]:
            raise ValueError("Prediction features must match the training columns.")
        if not np.isfinite(features).all():
            raise ValueError("Prediction features must be finite.")
        predictions = []
        for query in features:
            # Compute every Euclidean distance directly for one query at a time.
            differences = self.training_features_ - query
            distances = np.sqrt(np.sum(differences ** 2, axis=1))
            # Stable sorting preserves training-row order for equal distances.
            nearest_indices = np.argsort(distances, kind="stable")[:self.k]
            neighbor_labels = self.training_labels_[nearest_indices]
            labels, counts = np.unique(neighbor_labels, return_counts=True)
            # np.unique sorts labels; argmax chooses the first maximum count.
            predictions.append(labels[np.argmax(counts)])
        return np.asarray(predictions, dtype=self.training_labels_.dtype)
