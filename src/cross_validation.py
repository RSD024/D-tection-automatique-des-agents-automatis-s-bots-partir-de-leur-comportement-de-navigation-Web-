
"""Comparaison des modèles avec validation croisée imbriquée."""

from pathlib import Path

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT / "data" / "processed" / "modele1" / "train.csv"
RESULTS_DIR = ROOT / "results"

N_JOBS = 2


def main():

    # 1. Charger les données
    train = pd.read_csv(TRAIN_PATH)

    X_train = train.drop(columns=["label"])
    y_train = train["label"]

    print("Dimensions :", X_train.shape)

    # 2. Définir les modèles classiques
    models = {
        "Zero-R": DummyClassifier(strategy="most_frequent"),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),

        "Naive Bayes": GaussianNB(),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale"
            ))
        ])
    }

    # 3. Définir les métriques
    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            average="weighted",
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            average="weighted",
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            average="weighted",
            zero_division=0
        )
    }

    # 4. Validation externe
    outer_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    # 5. Évaluer les modèles classiques
    for name, model in models.items():

        print(f"\nValidation croisée : {name}")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=outer_cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=N_JOBS
        )

        results.append({
            "Model": name,
            "Accuracy_mean": scores["test_accuracy"].mean(),
            "Accuracy_std": scores["test_accuracy"].std(),
            "Precision_mean": scores["test_precision"].mean(),
            "Precision_std": scores["test_precision"].std(),
            "Recall_mean": scores["test_recall"].mean(),
            "Recall_std": scores["test_recall"].std(),
            "F1_mean": scores["test_f1"].mean(),
            "F1_std": scores["test_f1"].std()
        })

    # 6. Nested Cross-Validation pour Random Forest optimisé
    print("\nNested Cross-Validation : Random Forest Optimized")

    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=1
    )

    param_grid = {
        "n_estimators": [100],
        "max_depth": [None, 10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1]
    }

    inner_cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=43
    )

    nested_rf = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=inner_cv,
        n_jobs=N_JOBS,
        refit=True
    )

    nested_scores = cross_validate(
        nested_rf,
        X_train,
        y_train,
        cv=outer_cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=1
    )

    results.append({
        "Model": "Random Forest Optimized (Nested CV)",
        "Accuracy_mean": nested_scores["test_accuracy"].mean(),
        "Accuracy_std": nested_scores["test_accuracy"].std(),
        "Precision_mean": nested_scores["test_precision"].mean(),
        "Precision_std": nested_scores["test_precision"].std(),
        "Recall_mean": nested_scores["test_recall"].mean(),
        "Recall_std": nested_scores["test_recall"].std(),
        "F1_mean": nested_scores["test_f1"].mean(),
        "F1_std": nested_scores["test_f1"].std()
    })

    # 7. Comparaison
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1_mean",
        ascending=False
    )

    print("\n===== NESTED CROSS-VALIDATION =====")
    print(results_df.to_string(index=False))

    # 8. Sauvegarde
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULTS_DIR / "cross_validation_results.csv",
        index=False
    )

    print("\nRésultats enregistrés dans :")
    print(RESULTS_DIR / "cross_validation_results.csv")


if __name__ == "__main__":
    main()
