"""Entraîne et évalue le modèle 2 (profil du bot)."""
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

from preprocessing import ROOT, load_model_data


def main():
    X_train, y_train = load_model_data("modele2", "train")
    X_test, y_test = load_model_data("modele2", "test")

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, ROOT / "models" / "random_forest_profile.pkl")
    print(classification_report(y_test, model.predict(X_test), digits=4))


if __name__ == "__main__":
    main()