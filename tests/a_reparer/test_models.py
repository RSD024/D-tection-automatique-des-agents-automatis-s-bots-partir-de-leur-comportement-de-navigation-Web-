"""
Tests unitaires : modèles de machine learning, optimisation et chargement des artefacts.
"""

import json

import joblib
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.utils import (DATA_PROCESSED, FEATURE_COLS, MODELS_DIR, REPORTS_DIR, RESULTS_DIR,
                       TARGET_COL)


@pytest.fixture(scope="module")
def holdout():
    d = pd.read_csv(DATA_PROCESSED / "modele1" / "test.csv")
    return d[FEATURE_COLS], d[TARGET_COL]


def test_model_artifacts_exist():
    """Vérifie que le meilleur modèle et les modèles d'origine ont été sauvegardés."""
    assert (MODELS_DIR / "best_model.joblib").exists(), "best_model.joblib est manquant"
    for name in ["decision_tree", "knn", "logistic_regression", "naive_bayes", "random_forest"]:
        assert (MODELS_DIR / f"{name}.pkl").exists(), f"{name}.pkl est manquant"


def test_model_predict_sample(holdout):
    """Vérifie que le meilleur modèle se charge et prédit sur un petit échantillon."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    X_test, _ = holdout
    sample_df = X_test.head(2)

    preds = model.predict(sample_df)
    proba = model.predict_proba(sample_df)

    assert len(preds) == 2
    assert set(preds).issubset({0, 1})
    assert proba.shape == (2, 2)
    assert list(model.feature_names_in_) == FEATURE_COLS


def test_best_model_beats_baselines(holdout):
    """Le meilleur modèle dépasse nettement la référence Zero-R sur le jeu de test."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    X_test, y_test = holdout
    f1 = f1_score(y_test, model.predict(X_test))
    zero_r_f1 = f1_score(y_test, [1] * len(y_test))     # Zero-R : toujours « bot »
    assert f1 > zero_r_f1 + 0.2
    assert f1 > 0.99


@pytest.mark.parametrize("name", ["decision_tree", "knn", "logistic_regression", "naive_bayes", "random_forest"])
def test_saved_models_predict(name, holdout):
    """Chaque modèle .pkl se recharge et reçoit les 11 variables dans l'ordre d'entraînement."""
    model = joblib.load(MODELS_DIR / f"{name}.pkl")
    X_test, _ = holdout
    preds = model.predict(X_test.head(5))
    assert len(preds) == 5 and set(preds).issubset({0, 1})


def test_gridsearch_results_saved():
    """Les hyperparamètres retenus (GridSearchCV, K = 5) sont enregistrés pour chaque modèle."""
    best = json.loads((RESULTS_DIR / "best_params_m1.json").read_text())
    expected = {"Zero-R", "One-R", "KNN", "Decision Tree", "Random Forest", "Naive Bayes",
                "Logistic Regression", "SVM"}
    assert expected == set(best)
    assert best["Random Forest"]["n_estimators"] in (100, 200)


def test_benchmark_report_consistent():
    """Le benchmark CSV du dossier reports/ contient les 2 scénarios et le plancher Zero-R."""
    df = pd.read_csv(REPORTS_DIR / "bot_detector_report.csv")
    assert {"Scenario", "Model", "Tier", "Type", "Accuracy_Mean", "F1_Mean", "ROC_AUC_Mean",
            "Fit_Time_Seconds"} <= set(df.columns)
    assert set(df["Scenario"]) == {"full", "no_rate"}
    full = df[df["Scenario"] == "full"].set_index("Model")
    assert full.loc["Zero-R (Majoritaire)", "Accuracy_Mean"] == pytest.approx(0.5833, abs=0.005)
    assert full["F1_Mean"].idxmax() != "Zero-R (Majoritaire)"
    assert full.loc["Random Forest (RF)", "F1_Mean"] > 0.99
