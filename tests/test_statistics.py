"""
Tests unitaires : module de tests d'hypothèses statistiques.
"""

import numpy as np
import pandas as pd
import pytest

from src.statistical_tests import (benjamini_hochberg, compute_cramers_v, compute_rank_biserial,
                                   run_hypothesis_suite)


def test_cramers_v():
    """V de Cramér : borné dans [0, 1], 1 pour une association parfaite, ~0 pour l'indépendance."""
    v = compute_cramers_v(pd.DataFrame([[100, 20], [30, 90]]))
    assert 0.0 <= v <= 1.0
    assert compute_cramers_v(pd.DataFrame([[50, 0], [0, 50]])) == pytest.approx(1.0, abs=0.05)
    assert compute_cramers_v(pd.DataFrame([[50, 50], [50, 50]])) == pytest.approx(0.0, abs=1e-9)


def test_rank_biserial():
    """r biserial : > 0 si le second groupe est plus élevé, < 0 sinon, 0 pour des groupes identiques."""
    low = pd.Series([1.0, 2.0, 3.0, 4.0]).values
    high = pd.Series([10.0, 11.0, 12.0, 13.0]).values
    assert compute_rank_biserial(low, high) == pytest.approx(1.0)
    assert compute_rank_biserial(high, low) == pytest.approx(-1.0)
    assert compute_rank_biserial(low, low) == pytest.approx(0.0, abs=0.01)


def test_benjamini_hochberg():
    """Correction BH : valeurs connues, p ajustée >= p brute, bornée par 1, ordre conservé."""
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = benjamini_hochberg(p)
    assert np.allclose(adj, [0.02, 0.04, 0.04, 0.02])
    assert (adj >= p).all() and (adj <= 1).all()
    assert (benjamini_hochberg([0.9, 0.95]) <= 1).all()


def test_run_hypothesis_suite():
    """La suite renvoie 6 hypothèses structurées, rejetées avec les tailles d'effet attendues."""
    results = run_hypothesis_suite()
    assert len(results) == 6
    assert [r["id"] for r in results] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    for item in results:
        assert "id" in item
        assert "p_value_raw" in item
        assert "p_value_fdr" in item
        assert "effect_size_val" in item
        assert 0.0 <= item["p_value_fdr"] <= 1.0
        assert item["p_value_fdr"] >= item["p_value_raw"]
    by_id = {r["id"]: r for r in results}
    assert all(r["decision"] == "Rejeter H0" for r in results)
    assert by_id["H1"]["effect_size_val"] > 0.5          # le débit sépare fortement humains et bots
    assert abs(by_id["H2"]["effect_size_val"]) < 0.2     # effet faible (profils hétérogènes)
    assert by_id["H5"]["effect_size_val"] > 0.9          # static_asset_ratio dépend du profil
