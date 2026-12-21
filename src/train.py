"""Entraîne les modèles 1 et 2 avec prétraitement intégré (Pipeline)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from feature_selection import get_log1p_columns
from preprocessing import ROOT, load_model_data

MODELS = {
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "logistic_regression": LogisticRegression(max_iter=1000),
    "svm": SVC(),
}


def build_pipeline(model, log_columns):
    log = ColumnTransformer(
        [("log1p", FunctionTransformer(np.log1p), log_columns)],
        remainder="passthrough",
    )
    return Pipeline([("log", log), ("scale", StandardScaler()), ("model", model)])


def main():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for task in ("modele1", "modele2"):
        X_train, y_train = load_model_data(task, "train")
        X_test, y_test = load_model_data(task, "test")
        log_columns = get_log1p_columns(X_train)

        for name, model in MODELS.items():
            pipeline = build_pipeline(model, log_columns)
            scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
            pipeline.fit(X_train, y_train)
            joblib.dump(pipeline, ROOT / "models" / f"pipeline_{task}_{name}.pkl")
            rows.append({
                "tache": task,
                "modele": name,
                "f1_macro_cv": scores.mean(),
                "f1_macro_test": f1_score(y_test, pipeline.predict(X_test), average="macro"),
            })

    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "results" / "pipeline_results.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()