"""
Tests unitaires : algorithmes de clustering (PAM, DIANA) et résultats enregistrés.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score

from src.clustering import diana, pam
from src.utils import RESULTS_DIR


@pytest.fixture(scope="module")
def blobs():
    """Deux nuages bien séparés de 40 points chacun."""
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 0.3, (40, 2)), rng.normal(6, 0.3, (40, 2))])
    y = np.array([0] * 40 + [1] * 40)
    return X, y, squareform(pdist(X))


def test_pam_separates_blobs(blobs):
    """K-Medoids retrouve parfaitement deux nuages séparés ; les médoïdes sont des points réels."""
    X, y, D = blobs
    labels, medoids = pam(D, 2)
    assert adjusted_rand_score(y, labels) == pytest.approx(1.0)
    assert len(set(medoids)) == 2 and all(0 <= m < len(X) for m in medoids)


def test_pam_is_deterministic(blobs):
    """Même graine, même partition."""
    _, _, D = blobs
    a, _ = pam(D, 2, seed=1)
    b, _ = pam(D, 2, seed=1)
    assert (a == b).all()


def test_diana_separates_blobs(blobs):
    """DIANA (divisif) sépare aussi deux nuages bien distincts et renvoie k groupes non vides."""
    _, y, D = blobs
    labels = diana(D, 2)
    assert adjusted_rand_score(y, labels) == pytest.approx(1.0)
    assert len(np.unique(diana(D, 3))) == 3


def test_saved_clustering_results():
    """À k = 8, K-Means++ retrouve les 8 profils ; à k = 2 il ne retrouve pas humain / bot."""
    df = pd.read_csv(RESULTS_DIR / "clustering_results.csv")
    km8 = df[(df["Algo"] == "K-Means (k-means++)") & (df["k"] == 8)].iloc[0]
    assert km8["ARI_profile"] > 0.9
    km2 = df[(df["Algo"] == "K-Means (k-means++)") & (df["k"] == 2)].iloc[0]
    assert km2["ARI_label"] < 0.2
    assert df["Silhouette"].between(-1, 1).all()
    assert (df["DBI"] >= 0).all()
