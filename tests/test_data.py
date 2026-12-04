"""
Tests unitaires : acquisition et validation des données brutes (bot_sessions.csv).
"""

import numpy as np
import pandas as pd
import pytest

from src.utils import (CONSTANT_COLS, DATA_RAW, N_RAW_COLUMNS, PROFILE_COL, REDUNDANT_COLS,
                       TARGET_COL)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA_RAW)


def test_raw_data_exists():
    """Vérifie que le fichier brut est présent."""
    assert DATA_RAW.exists(), f"Fichier de données manquant : {DATA_RAW}"


def test_raw_data_schema(raw):
    """Vérifie les dimensions, la cible et l'absence de valeurs manquantes."""
    assert len(raw) == 30_000, f"30 000 sessions attendues, obtenu {len(raw)}"
    assert raw.shape[1] == N_RAW_COLUMNS, f"{N_RAW_COLUMNS} colonnes attendues, obtenu {raw.shape[1]}"
    assert TARGET_COL in raw.columns and PROFILE_COL in raw.columns
    assert raw.isnull().sum().sum() == 0, "Le jeu brut contient des valeurs manquantes"
    assert raw.duplicated().sum() == 0, "Le jeu brut contient des doublons"


def test_target_binary(raw):
    """Vérifie que la cible est binaire (0 = humain, 1 = bot) et modérément déséquilibrée."""
    assert set(raw[TARGET_COL].unique()) == {0, 1}
    bot_share = raw[TARGET_COL].mean()
    assert 0.55 < bot_share < 0.62, f"Part de bots inattendue : {bot_share:.3f}"


def test_profiles_determine_label(raw):
    """Vérifie les 8 profils et la dépendance fonctionnelle profile -> label."""
    assert raw[PROFILE_COL].nunique() == 8
    assert (raw.groupby(PROFILE_COL)[TARGET_COL].nunique() == 1).all()
    bots = set(raw.loc[raw[TARGET_COL] == 1, PROFILE_COL])
    assert bots == {"scraper", "scanner", "polite_scraper", "headless_browser", "brute_force"}


def test_constant_and_redundant_columns(raw):
    """Vérifie les constats de l'audit : 1 colonne constante et 3 colonnes redondantes."""
    for c in CONSTANT_COLS:
        assert raw[c].nunique() == 1, f"{c} devrait être constante"
    assert (raw["distinct_usernames"] == raw["auth_failure_rate"]).all()
    assert (raw["auth_failure_count"] == raw["auth_failure_rate"] * raw["request_count"]).all()
    expected = 1 - raw["distinct_paths"] / raw["request_count"]
    assert np.abs(raw["path_repeat_ratio"] - expected).max() < 1e-9
    assert set(REDUNDANT_COLS) <= set(raw.columns)


def test_logical_consistency(raw):
    """Vérifie les contraintes logiques d'un vrai journal de sessions."""
    for c in ["static_asset_ratio", "error_rate", "not_found_rate", "auth_failure_rate"]:
        assert raw[c].between(0, 1).all(), f"{c} hors de [0, 1]"
    assert (raw["distinct_paths"] <= raw["request_count"]).all()
    assert (raw["error_rate"] + 1e-9 >= raw["not_found_rate"] + raw["auth_failure_rate"]).all()
    assert (raw["requests_per_minute"] > 0).all()
