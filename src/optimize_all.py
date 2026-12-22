"""GridSearchCV (5 plis) pour tous les modèles réglables, puis métriques et ROC.

Usage : python src/optimize_all.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from one_r import OneR
from preprocessing import ROOT

SEARCHES = {
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 9, 15], "model__weights": ["uniform", "distance"]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=42),
                      {"model__max_depth": [4, 8, 12, None], "model__min_samples_leaf": [1, 5, 20]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"model__n_estimators": [100, 200], "model__max_depth": [10, None]}),
    "Naive Bayes": (GaussianNB(), {"model__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5]}),
    "Logistic Regression": (LogisticRegression(max_iter=3000), {"model__C": [0.01, 0.1, 1, 10]}),
    "SVM": (SVC(), {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.1]}),
}


def main() -> None:
    folder = ROOT / "data" / "processed" / "modele1"
    train, test = pd.read_csv(folder / "train.csv"), pd.read_csv(folder / "test.csv")
    X, y = train.drop(columns="label"), train["label"]
    X_test, y_test = test.drop(columns="label"), test["label"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fitted = {
        "Zero-R": (DummyClassifier(strategy="most_frequent").fit(X, y), None, ""),
        "One-R": (OneR().fit(X, y), None, ""),
    }
    for name, (model, grid) in SEARCHES.items():
        print("Optimisation :", name, flush=True)
        pipeline = Pipeline([("scale", StandardScaler()), ("model", model)])
        search = GridSearchCV(pipeline, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X, y)
        fitted[name] = (search.best_estimator_, search.best_score_, str(search.best_params_))

    rows = []
    figure, ax = plt.subplots(figsize=(8, 6))
    for name, (model, cv_f1, params) in fitted.items():
        pred = model.predict(X_test)
        score = (model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba")
                 else model.decision_function(X_test))
        rows.append({
            "model": name, "cv_f1": cv_f1,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, score),
            "best_params": params,
        })
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=ax)
    out = ROOT / "results"
    result = pd.DataFrame(rows)
    result.to_csv(out / "optimization_results.csv", index=False)
    ax.set_title("Courbes ROC (jeu de test)")
    figure.savefig(out / "roc_curves.png", dpi=150, bbox_inches="tight")
    print(result.drop(columns="best_params").to_string(index=False))


if __name__ == "__main__":
    main()
