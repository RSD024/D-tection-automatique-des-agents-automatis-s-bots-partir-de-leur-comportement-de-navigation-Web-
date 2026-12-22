import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from batch import predict_batch
from preprocessing import ROOT


def test_batch_predictions():
    df = pd.read_csv(ROOT / "data" / "processed" / "modele1" / "train.csv")
    features = [c for c in df.columns if c != "label"]
    model1 = RandomForestClassifier(n_estimators=20, random_state=42)
    model1.fit(df[features], df["label"])

    out = predict_batch(df.head(50), model1, None, features)
    assert len(out) == 50
    assert set(out["resultat"]) <= {"bot", "non-bot"}

    with pytest.raises(ValueError):
        predict_batch(df.drop(columns=features[0]), model1, None, features)