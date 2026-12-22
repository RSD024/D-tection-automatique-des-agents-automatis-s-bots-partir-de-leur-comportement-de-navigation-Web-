"""One-R : référence qui décide avec une seule variable."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier


class OneR(ClassifierMixin, BaseEstimator):
    """Choisit la variable dont les règles par intervalles se trompent le moins."""

    def __init__(self, max_bins=6):
        self.max_bins = max_bins

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        best = None
        for j in range(X.shape[1]):
            tree = DecisionTreeClassifier(
                max_leaf_nodes=self.max_bins, min_samples_leaf=6, random_state=42
            ).fit(X[:, [j]], y)
            score = tree.score(X[:, [j]], y)
            if best is None or score > best[0]:
                best = (score, j, tree)
        _, self.feature_, self.rule_ = best
        return self

    def predict(self, X):
        return self.rule_.predict(np.asarray(X, dtype=float)[:, [self.feature_]])

    def predict_proba(self, X):
        return self.rule_.predict_proba(np.asarray(X, dtype=float)[:, [self.feature_]])
