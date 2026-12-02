
import pandas as pd
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Charger les données d'entraînement
train = pd.read_csv("data/processed/modele1/train.csv")

# 2. Séparer les variables explicatives et la cible
X_train = train.drop(columns=["label"])
y_train = train["label"]

# 3. Créer un pipeline avec standardisation et SVM
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=42
    ))
])

# 4. Entraîner le modèle
model.fit(X_train, y_train)

# 5. Sauvegarder le modèle
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm.pkl")

print("SVM entraîné et sauvegardé avec succès !")
