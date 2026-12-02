
"""Optimisation des hyperparamètres du modèle Random Forest."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "modele1" / "train.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main():
    # 1. Vérifier et charger les données d'entraînement
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable : {TRAIN_PATH}")

    train = pd.read_csv(TRAIN_PATH)

    X_train = train.drop(columns=["label"])
    y_train = train["label"]

    print("Dimensions :", X_train.shape)
    print("Répartition des classes :")
    print(y_train.value_counts())

    # 2. Définir le modèle
    model = RandomForestClassifier(
        random_state=42,
        n_jobs=1
    )

    # 3. Définir les hyperparamètres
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

    # 5. GridSearchCV
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    # 6. Résultats
    print("\n===== OPTIMISATION RANDOM FOREST =====")
    print("Nombre de combinaisons :", len(grid_search.cv_results_["params"]))
    print("Meilleurs paramètres :", grid_search.best_params_)
    print("Meilleur F1 moyen :", round(grid_search.best_score_, 6))

    # 7. Sauvegarder le meilleur modèle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        grid_search.best_estimator_,
        MODELS_DIR / "random_forest_optimized.pkl"
    )

    # 8. Sauvegarder les résultats
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(grid_search.cv_results_)

    results.to_csv(
        RESULTS_DIR / "random_forest_grid_search.csv",
        index=False
    )

    print("\nModèle sauvegardé.")
    print("Résultats enregistrés dans results/random_forest_grid_search.csv")


if __name__ == "__main__":
    main()
