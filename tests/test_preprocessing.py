"""
Tests unitaires : prétraitement (nettoyage, découpage stratifié, jeux modele1 / modele2).
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import build_model_datasets, clean_dataset, split_train_test
from src.utils import (DATA_PROCESSED, DATA_RAW, DROPPED_COLS, FEATURE_COLS, PROFILE_COL,
                       SEED, TARGET_COL)


@pytest.fixture(scope="module")
def clean():
    return clean_dataset(pd.read_csv(DATA_RAW))


@pytest.fixture(scope="module")
def split(clean):
    return split_train_test(clean)


def test_clean_dataset_columns(clean):
    """Les 4 colonnes constantes / redondantes sont retirées ; il reste 11 variables + 2 cibles."""
    assert not set(DROPPED_COLS) & set(clean.columns)
    assert [c for c in clean.columns if c not in (TARGET_COL, PROFILE_COL)] == FEATURE_COLS
    assert clean.shape == (30_000, 13)
    assert clean.isnull().sum().sum() == 0


def test_clean_dataset_types_and_negative_zero(clean):
    """Les entiers déguisés en flottants sont convertis ; plus de zéros négatifs."""
    for c in ["request_count", "distinct_paths", "max_depth", "distinct_depths"]:
        assert pd.api.types.is_integer_dtype(clean[c]), f"{c} devrait être entier"
    assert not ((clean["path_entropy"] == 0) & np.signbit(clean["path_entropy"])).any()


def test_clean_dataset_does_not_modify_input():
    """clean_dataset travaille sur une copie du DataFrame d'entrée."""
    raw = pd.read_csv(DATA_RAW)
    before = raw.copy()
    clean_dataset(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_split_shapes_and_disjoint(clean, split):
    """Découpage 80 / 20 : 24 000 / 6 000 lignes, sans recouvrement."""
    train, test = split
    assert len(train) + len(test) == len(clean) == 30_000
    assert len(train) == 24_000 and len(test) == 6_000
    assert not set(train.index) & set(test.index)


def test_split_is_stratified_on_profile(split):
    """Chaque profil a la même proportion (à 0,1 point près) dans train et test."""
    train, test = split
    p = pd.DataFrame({"tr": train[PROFILE_COL].value_counts(normalize=True),
                      "te": test[PROFILE_COL].value_counts(normalize=True)})
    assert (p["tr"] - p["te"]).abs().max() < 0.001


def test_split_is_reproducible(clean):
    """La graine fixe (42) rend le découpage déterministe."""
    a, _ = split_train_test(clean, seed=SEED)
    b, _ = split_train_test(clean, seed=SEED)
    assert a.index.equals(b.index)


def test_model_datasets_structure(split):
    """modele1 : 11 variables + label ; modele2 : lignes de bots uniquement, cible = profil."""
    datasets = build_model_datasets(*split)
    tr1, te1 = datasets["modele1"]
    assert list(tr1.columns) == FEATURE_COLS + [TARGET_COL]
    assert tr1.shape == (24_000, 12) and te1.shape == (6_000, 12)
    tr2, te2 = datasets["modele2"]
    assert list(tr2.columns) == FEATURE_COLS + [PROFILE_COL]
    assert tr2.shape == (14_000, 12) and te2.shape == (3_500, 12)
    assert tr2[PROFILE_COL].nunique() == 5


def test_saved_modele1_matches_split(split):
    """Les fichiers enregistrés correspondent exactement au découpage recalculé."""
    train, test = split
    saved_tr = pd.read_csv(DATA_PROCESSED / "modele1" / "train.csv")
    saved_te = pd.read_csv(DATA_PROCESSED / "modele1" / "test.csv")
    assert saved_tr.shape == (24_000, 12) and saved_te.shape == (6_000, 12)
    assert (saved_tr[TARGET_COL].values == train[TARGET_COL].values).all()
    assert (saved_te[TARGET_COL].values == test[TARGET_COL].values).all()
    assert np.allclose(saved_tr["requests_per_minute"], train["requests_per_minute"])
