"""
Tests unitaires : cohérence interne des fichiers de résultats (results/).
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.utils import FEATURE_COLS, RESULTS_DIR

MODELS = ["Zero-R", "One-R", "KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "SVM"]


@pytest.fixture(scope="module")
def comparison():
    return pd.read_csv(RESULTS_DIR / "model_comparison_m1.csv").set_index("Model")


def test_model_comparison_complete_and_bounded(comparison):
    """Les 8 modèles sont présents et toutes les métriques sont dans [0, 1]."""
    assert set(comparison.index) == set(MODELS)
    for c in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_F1_mean"]:
        assert comparison[c].between(0, 1).all(), c


def test_zero_r_is_majority_baseline(comparison):
    """Zero-R prédit toujours « bot » : accuracy = part de bots du test, rappel = 1, AUC = 0,5."""
    z = comparison.loc["Zero-R"]
    assert z["Accuracy"] == pytest.approx(0.5833, abs=0.001)
    assert z["Recall"] == pytest.approx(1.0)
    assert z["ROC_AUC"] == pytest.approx(0.5)


def test_models_beat_baselines(comparison):
    """Tous les modèles avancés dépassent One-R, qui dépasse Zero-R."""
    advanced = ["KNN", "Decision Tree", "Random Forest", "Naive Bayes", "Logistic Regression", "SVM"]
    assert comparison.loc["One-R", "F1"] > comparison.loc["Zero-R", "F1"]
    assert (comparison.loc[advanced, "F1"] > comparison.loc["One-R", "F1"]).all()


def test_cv_and_test_scores_agree(comparison):
    """Pas de signe de sur-ajustement : F1 de validation croisée et F1 de test proches (< 0,01)."""
    adv = comparison.drop(index=["Zero-R"])
    assert ((adv["F1"] - adv["CV_F1_mean"]).abs() < 0.01).all()


def test_errors_by_profile_consistent():
    """Le total des erreurs est la somme des profils ; les effectifs de test totalisent 6 000."""
    e = pd.read_csv(RESULTS_DIR / "errors_by_profile.csv", index_col=0)
    body, total = e.drop(index="TOTAL"), e.loc["TOTAL"]
    assert total["n_test"] == 6000 == body["n_test"].sum()
    for m in [c for c in e.columns if c != "n_test"]:
        assert body[m].sum() == total[m]
    assert total["Zero-R"] == 6000 - round(0.5833 * 6000)       # Zero-R se trompe sur tous les humains


def test_error_counts_match_accuracy(comparison):
    """Le nombre d'erreurs du fichier par profil recoupe l'accuracy du comparatif."""
    e = pd.read_csv(RESULTS_DIR / "errors_by_profile.csv", index_col=0).loc["TOTAL"]
    for m in MODELS:
        assert e[m] == pytest.approx(6000 * (1 - comparison.loc[m, "Accuracy"]), abs=1)


def test_statistical_tests_file():
    """Six hypothèses, p corrigées >= p brutes, décisions cohérentes avec alpha = 0,05."""
    t = pd.read_csv(RESULTS_DIR / "statistical_tests.csv")
    assert len(t) == 6 and list(t["id"]) == [f"H{i}" for i in range(1, 7)]
    assert (t["p_fdr"] >= t["p_brut"] - 1e-300).all()
    assert ((t["p_fdr"] < 0.05) == (t["decision"] == "Rejeter H0")).all()


def test_gridsearch_files_and_best_params():
    """Un fichier GridSearchCV par modèle optimisé, avec 5 plis ; hyperparamètres retenus dans la grille."""
    for m in ["KNN", "Decision_Tree", "Random_Forest", "Naive_Bayes", "Logistic_Regression", "SVM"]:
        g = pd.read_csv(RESULTS_DIR / f"gridsearch_m1_{m}.csv")
        assert {"mean_test_score", "std_test_score", "rank_test_score"} <= set(g.columns)
        assert "split4_test_score" in g.columns and "split5_test_score" not in g.columns   # K = 5
    best = json.loads((RESULTS_DIR / "best_params_m1.json").read_text())
    assert best["KNN"]["m__n_neighbors"] in [1, 3, 5, 7, 11, 15, 21]
    assert best["Logistic Regression"]["m__C"] in [0.01, 0.1, 1, 10, 100]


def test_feature_importance_files():
    """Les importances de Gini sont normalisées ; la comparaison couvre les 11 variables."""
    imp = pd.read_csv(RESULTS_DIR / "feature_importance_rf_m1.csv", index_col=0)["importance"]
    assert imp.sum() == pytest.approx(1.0, abs=1e-6)
    comp = pd.read_csv(RESULTS_DIR / "feature_importance_comparison.csv", index_col=0)
    assert list(comp.index) == FEATURE_COLS or set(comp.index) == set(FEATURE_COLS)
    assert (comp["Gini"] >= 0).all()


def test_cv_fold_scores_shape():
    """Cinq plis par modèle dans le fichier des scores par pli."""
    f = pd.read_csv(RESULTS_DIR / "cv_fold_scores_f1.csv")
    assert f.shape == (5, 8)
    assert (f > 0.7).all().all()                    # même la référence Zero-R dépasse 0,73 en F1
