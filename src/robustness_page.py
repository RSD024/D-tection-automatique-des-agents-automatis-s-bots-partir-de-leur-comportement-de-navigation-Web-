"""Page Streamlit : résultats des tests de robustesse."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"


def show(title, filename, x, y):
    st.subheader(title)
    path = RESULTS / filename
    if not path.is_file():
        st.info("Résultats absents : lancez python src/robustness.py")
        return
    df = pd.read_csv(path)
    fig = px.bar(df, x=x, y=y, barmode="group", range_y=[0, 1])
    st.plotly_chart(fig, key=filename)
    st.dataframe(df, hide_index=True)


def page_robustness():
    st.title("🛡️ Robustesse et limites")
    st.caption("Modèle 1, Random Forest. Taux entre 0 et 1.")
    show("Scénarios de perturbation", "robustness.csv",
         "scenario", ["rappel_bots", "faux_positifs"])
    show("Profils absents de l'entraînement", "unseen_profiles.csv",
         "profil_inconnu", "taux_detection")
    st.warning(
        "De bons scores sur les profils connus ne garantissent pas "
        "la détection d'un nouveau type de bot."
    )