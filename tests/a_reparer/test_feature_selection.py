"""
Tests unitaires : sélection des variables (colonnes constantes, redondantes, asymétrie).
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_selection import (describe_model_inputs, detect_constant_columns, detect_integer_floats,
                                   get_columns_to_drop, get_features, get_log1p_columns,
                                   high_correlation_pairs, skew_stats)
from src.preprocessing import clean_dataset
from src.utils import DATA_RAW, DROPPED_COLS, FEATURE_COLS


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA_RAW)


def test_detect_constant_columns_toy():
    """Une colonne à valeur unique est détectée, pas une colonne variable."""
    df = pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3], "c": ["x", "x", "x"]})
    assert detect_constant_columns(df) == ["a", "c"]


def test_detect_integer_floats_toy():
    """Un flottant ne contenant que des entiers est signalé ; un vrai flottant non."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.5, 2.0, 3.0], "c": [1, 2, 3]})
    assert "a" in detect_integer_floats(df)
    assert "b" not in detect_integer_floats(df)


def test_columns_to_drop_on_raw(raw):
    """Les 4 colonnes à retirer sont exactement celles de l'audit."""
    assert set(get_columns_to_drop(raw)) == set(DROPPED_COLS)


def test_features_on_clean(raw):
    """Les 11 variables explicatives sont conservées, sans cible ni profil."""
    assert get_features(clean_dataset(raw)) == FEATURE_COLS


def test_high_correlation_pairs(raw):
    """Les redondances sont détectées avant nettoyage et ont disparu après."""
    before = high_correlation_pairs(raw)
    assert ("auth_failure_rate", "distinct_usernames") in before.index
    assert before.max() == pytest.approx(1.0)
    assert high_correlation_pairs(clean_dataset(raw)).empty


def test_high_correlation_pairs_toy():
    """Une paire parfaitement corrélée est trouvée, une paire indépendante non."""
    rng = np.random.RandomState(0)
    x = rng.normal(size=500)
    df = pd.DataFrame({"x": x, "y": 2 * x + 1, "z": rng.normal(size=500)})
    pairs = high_correlation_pairs(df, threshold=0.95)
    assert list(pairs.index) == [("x", "y")]


def test_log1p_candidates(raw):
    """Les trois variables asymétriques et non bornées sont candidates à log1p."""
    clean = clean_dataset(raw)
    assert set(get_log1p_columns(clean)) == {"request_count", "distinct_paths", "requests_per_minute"}
    stats = skew_stats(clean)
    assert stats.loc["request_count", "skew"] > 1
    assert abs(stats.loc["path_entropy", "skew"]) < 1


def test_describe_model_inputs(raw):
    """Le résumé des entrées des modèles est cohérent avec les décisions de nettoyage."""
    d = describe_model_inputs(raw)
    assert set(d["to_drop"]) == set(DROPPED_COLS)
    assert list(d["features"]) == FEATURE_COLS
