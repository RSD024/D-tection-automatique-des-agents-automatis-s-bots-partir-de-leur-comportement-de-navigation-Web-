
"""Optimisation des hyperparamètres du modèle Random Forest."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "dataClean" / "modele1" / "train.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main():
    # 1. Charger les données d'entraînement
    train = pd.read_csv(TRAIN_PATH)

    X_train = train.drop(columns=["label"])
    y_train = train["label"]

    # 2. Définir le modèle
    model = RandomForestClassifier(
        random_state=42,
        n_jobs=1
    )

    # 3. Définir les combinaisons à tester
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    # 4. Validation croisée stratifiée à 5 plis
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 5. Recherche des meilleurs hyperparamètres
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    grid_search.fit(X_train, y_train)

    # 6. Afficher les meilleurs résultats
    print("\n===== OPTIMISATION RANDOM FOREST =====")
    print("Meilleurs paramètres :", grid_search.best_params_)
    print("Meilleur F1 moyen :", grid_search.best_score_)

    # 7. Sauvegarder le meilleur modèle
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        grid_search.best_estimator_,
        MODELS_DIR / "random_forest_optimized.pkl"
    )

    # 8. Sauvegarder tous les résultats
    RESULTS_DIR.mkdir(exist_ok=True)

    results = pd.DataFrame(grid_search.cv_results_)
    results.to_csv(
        RESULTS_DIR / "random_forest_grid_search.csv",
        index=False
    )

    print("\nMeilleur modèle sauvegardé.")
    print("Résultats enregistrés dans results/random_forest_grid_search.csv")


if __name__ == "__main__":
    main()
