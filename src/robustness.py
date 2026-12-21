"""Teste la robustesse du modèle 1 (bot / non-bot)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

from preprocessing import (ROOT, clean_dataset, load_model_data, load_raw,
                           split_train_test)


def evaluate(name, model, X, y):
    pred = model.predict(X)
    return {
        "scenario": name,
        "rappel_bots": recall_score(y, pred),
        "faux_positifs": 1 - recall_score(y, pred, pos_label=0),
        "f1_macro": f1_score(y, pred, average="macro"),
    }


def forest(X, y):
    return RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)


def main():
    X_train, y_train = load_model_data("modele1", "train")
    X_test, y_test = load_model_data("modele1", "test")
    model = forest(X_train, y_train)
    rows = [evaluate("reference", model, X_test, y_test)]

    # 1. Sans les deux variables de volume et de vitesse
    drop = ["request_count", "requests_per_minute"]
    reduced = forest(X_train.drop(columns=drop), y_train)
    rows.append(evaluate("sans volume/vitesse", reduced, X_test.drop(columns=drop), y_test))

    # 2. Bruit multiplicatif sur le test
    rng = np.random.default_rng(42)
    for level in (0.1, 0.3, 0.5):
        noise = rng.lognormal(0, level, X_test.shape)
        rows.append(evaluate(f"bruit {level}", model, X_test * noise, y_test))

    # 3. Bots ralentis
    slow = X_test.copy()
    slow.loc[y_test == 1, "requests_per_minute"] /= 10
    rows.append(evaluate("bots 10x plus lents", model, slow, y_test))

    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # 4. Profil de bot jamais vu pendant l'entraînement
    train, test = split_train_test(clean_dataset(load_raw()))
    features = list(X_train.columns)
    unseen = []
    for profile in sorted(train.loc[train.label == 1, "profile"].unique()):
        known = train[train.profile != profile]
        target = test[test.profile == profile]
        m = forest(known[features], known.label)
        unseen.append({"profil_inconnu": profile,
                       "taux_detection": m.predict(target[features]).mean()})
    print()
    print(pd.DataFrame(unseen).round(4).to_string(index=False))

    out = ROOT / "results"
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)
    pd.DataFrame(unseen).to_csv(out / "unseen_profiles.csv", index=False)


if __name__ == "__main__":
    main()
