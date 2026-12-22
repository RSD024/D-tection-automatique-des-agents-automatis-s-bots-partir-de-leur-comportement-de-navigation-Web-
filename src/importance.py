"""Importance des variables d'un modèle à base d'arbres."""
import pandas as pd
import plotly.express as px
import streamlit as st


def importance_table(model, features):
    """Retourne les importances, ou None si le modèle n'en fournit pas."""
    values = getattr(model, "feature_importances_", None)
    if values is None or len(values) != len(features):
        return None
    table = pd.DataFrame({"variable": features, "importance": values})
    return table.sort_values("importance")


def show_importance(title, model, features):
    st.subheader(title)
    table = importance_table(model, features)
    if table is None:
        st.info("Choisissez un modèle Random Forest ou un arbre de décision.")
        return
    st.plotly_chart(px.bar(table, x="importance", y="variable", orientation="h"), key=f"importance_{title}")


def page_importance(model1, model2, features):
    st.title("🧩 Importance des variables")
    st.caption(
        "Importance globale dans le modèle : elle n'explique pas une "
        "session en particulier et ne prouve pas une causalité."
    )
    show_importance("Modèle 1 — bot / non-bot", model1, features)
    show_importance("Modèle 2 — profil de bot", model2, features)