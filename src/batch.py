"""Page Streamlit : prédiction sur un fichier CSV."""
import pandas as pd
import streamlit as st


def predict_batch(df, model1, model2, features):
    """Retourne les variables accompagnées des prédictions."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.empty or X.isna().any().any() or (X < 0).any().any():
        raise ValueError("Fichier vide, ou valeurs manquantes, non numériques ou négatives.")

    out = X.copy()
    is_bot = model1.predict(X).astype(str) == "1"
    out["resultat"] = ["bot" if b else "non-bot" for b in is_bot]
    out["profil"] = ""
    if model2 is not None and is_bot.any():
        out.loc[is_bot, "profil"] = model2.predict(X[is_bot])
    return out


def page_batch(model1, model2, features):
    st.title("📂 Prédiction par lot")

    if model1 is None:
        st.warning("Chargez le modèle 1 ou activez le mode démo.")
        return

    file = st.file_uploader("Fichier CSV de sessions", type=["csv"], key="batch_csv")
    if file is None:
        st.caption("Colonnes attendues : " + ", ".join(features))
        return

    try:
        out = predict_batch(pd.read_csv(file), model1, model2, features)
    except Exception as error:
        st.error(str(error))
        return

    n_bots = int((out["resultat"] == "bot").sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Sessions", len(out))
    c2.metric("Bots détectés", n_bots)
    c3.metric("Part de bots", f"{n_bots / len(out):.1%}")

    st.dataframe(out.head(500))
    st.download_button(
        "Télécharger les résultats",
        out.to_csv(index=False).encode("utf-8"),
        "predictions.csv",
        "text/csv",
    )