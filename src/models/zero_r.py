
import pandas as pd
import joblib
import os

from sklearn.dummy import DummyClassifier

# 1. Charger les données d'entraînement
train = pd.read_csv("data/processed/modele1/train.csv")

# 2. Séparer les variables explicatives et la cible
X_train = train.drop(columns=["label"])
y_train = train["label"]

# 3. Créer le modèle Zero-R
model = DummyClassifier(strategy="most_frequent")

# 4. Entraîner le modèle
model.fit(X_train, y_train)

# 5. Sauvegarder le modèle
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/zero_r.pkl")

print("Zero-R entraîné et sauvegardé avec succès !")
print("Classe majoritaire :", model.classes_[model.class_prior_.argmax()])
