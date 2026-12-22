"""
Dashboard Streamlit — Détection et classification de sessions de bots
======================================================================

Modèle 1 : classification binaire (label 0/1)
Modèle 2 : classification multi-classe (profile)

Lancement :
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scipy.stats import gaussian_kde
from src.batch import page_batch
from src.importance import page_importance
from src.robustness_page import page_robustness
from src.style import apply_style

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ============================================================
# 0. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bot Sessions Dashboard",
    page_icon="🤖",
    layout="wide",
)

apply_style()
BASE = Path(__file__).resolve().parent

SEARCH_DIRS = [
    BASE,
    BASE / "data",
    BASE / "models",
    BASE / "results",
    BASE / "data" / "dataClean",
    Path.cwd(),
]

FEATURES = [
    "request_count",
    "distinct_paths",
    "path_entropy",
    "static_asset_ratio",
    "error_rate",
    "not_found_rate",
    "auth_failure_rate",
    "requests_per_minute",
    "interval_cv",
    "max_depth",
    "distinct_depths",
]

INT_FEATURES = {
    "request_count",
    "distinct_paths",
    "max_depth",
    "distinct_depths",
}

RANGES = {
    "request_count": (1, 300, 24),
    "distinct_paths": (1, 100, 8),
    "path_entropy": (0.0, 7.0, 2.85),
    "static_asset_ratio": (0.0, 1.0, 0.11),
    "error_rate": (0.0, 1.0, 0.0),
    "not_found_rate": (0.0, 1.0, 0.0),
    "auth_failure_rate": (0.0, 1.0, 0.0),
    "requests_per_minute": (0.0, 1000.0, 42.5),
    "interval_cv": (0.0, 3.0, 1.05),
    "max_depth": (0, 5, 3),
    "distinct_depths": (1, 6, 2),
}

PRESETS = {
    "🧑 Session type humaine": {
        "request_count": 20,
        "distinct_paths": 12,
        "path_entropy": 3.2,
        "static_asset_ratio": 0.35,
        "error_rate": 0.0,
        "not_found_rate": 0.0,
        "auth_failure_rate": 0.0,
        "requests_per_minute": 6.0,
        "interval_cv": 1.3,
        "max_depth": 3,
        "distinct_depths": 3,
    },

    "🔎 Session type scanner": {
        "request_count": 80,
        "distinct_paths": 40,
        "path_entropy": 5.2,
        "static_asset_ratio": 0.0,
        "error_rate": 0.6,
        "not_found_rate": 0.55,
        "auth_failure_rate": 0.0,
        "requests_per_minute": 300.0,
        "interval_cv": 0.3,
        "max_depth": 3,
        "distinct_depths": 4,
    },

    "🔐 Session type brute-force": {
        "request_count": 100,
        "distinct_paths": 2,
        "path_entropy": 0.5,
        "static_asset_ratio": 0.0,
        "error_rate": 0.9,
        "not_found_rate": 0.0,
        "auth_failure_rate": 0.9,
        "requests_per_minute": 400.0,
        "interval_cv": 0.05,
        "max_depth": 1,
        "distinct_depths": 1,
    },
}

FILES = {
    "raw": ["bot_sessions.csv"],
    "train_m1": ["modele1/train.csv"],
    "test_m1": ["modele1/test.csv"],
    "train_m2": ["modele2/train.csv"],
    "test_m2": ["modele2/test.csv"],
    "results": [
        "evaluation_results.csv",
        "results/evaluation_results.csv",
    ],
}


# ============================================================
# 1. UTILITAIRES DE CHARGEMENT
# ============================================================

def find_file(names: list[str]) -> Path | None:
    """Recherche un fichier dans les dossiers du projet."""

    for directory in SEARCH_DIRS:
        for name in names:
            path = directory / name

            if path.is_file():
                return path

    return None


@st.cache_data(show_spinner=False)
def read_csv_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


def get_dataset(key: str) -> pd.DataFrame | None:
    """Charge un CSV depuis le projet ou depuis un upload."""

    uploaded = st.session_state.get(f"upload_{key}")

    if uploaded is not None:
        return read_csv_bytes(uploaded.getvalue())

    path = find_file(FILES[key])

    if path is not None:
        return read_csv_path(str(path))

    return None


@st.cache_resource(show_spinner=False)
def load_model_path(path: str):
    return joblib.load(path)


def discover_models() -> list[Path]:
    """Recherche les modèles sauvegardés."""

    found = []

    for directory in SEARCH_DIRS:
        if directory.is_dir():
            for extension in ("*.pkl", "*.joblib"):
                found.extend(directory.glob(extension))

    return list(dict.fromkeys(found))


def get_model_classes(model):
    """Récupère les classes du modèle ou du dernier estimateur."""

    classes = getattr(model, "classes_", None)

    if classes is None and hasattr(model, "steps"):
        classes = getattr(model.steps[-1][1], "classes_", None)

    return classes


def model_task(model) -> str | None:
    """Détermine si le modèle est binaire ou multi-classe."""

    classes = get_model_classes(model)

    if classes is None:
        return None

    return (
        "binary"
        if set(map(str, classes)) <= {"0", "1"}
        else "multi"
    )


@st.cache_resource(show_spinner="Entraînement du modèle démo...")
def train_demo_model(_df: pd.DataFrame):
    """Entraîne un Random Forest de démonstration."""

    X = _df[FEATURES]
    y = _df.iloc[:, -1]

    model = RandomForestClassifier(
        n_estimators=150,
        n_jobs=-1,
        random_state=42,
    )

    return model.fit(X, y)


def split_xy(df: pd.DataFrame):
    """Sépare les variables explicatives et la cible."""

    X = df[FEATURES]
    y = df.iloc[:, -1]

    return X, y


def compute_metrics(y_true, y_pred, task: str) -> dict:
    """Calcule les métriques de classification."""

    yt = pd.Series(y_true).astype(str)
    yp = pd.Series(y_pred).astype(str)

    if task == "binary":
        options = {
            "average": "binary",
            "pos_label": "1",
            "zero_division": 0,
        }
        f1_label = "F1"
    else:
        options = {
            "average": "macro",
            "zero_division": 0,
        }
        f1_label = "F1 macro"

    return {
        "Accuracy": accuracy_score(yt, yp),
        "Précision": precision_score(yt, yp, **options),
        "Rappel": recall_score(yt, yp, **options),
        f1_label: f1_score(yt, yp, **options),
    }


def plot_confusion(y_true, y_pred, title: str):
    """Construit une matrice de confusion."""

    yt = pd.Series(y_true).astype(str)
    yp = pd.Series(y_pred).astype(str)

    labels = sorted(set(yt) | set(yp))

    cm = confusion_matrix(
        yt,
        yp,
        labels=labels,
    )

    return px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Prédit",
            "y": "Réel",
            "color": "Sessions",
        },
        title=title,
    )


def missing_warning(name: str):
    st.warning(
        f"⚠️ **{name}** introuvable. "
        "Placez-le à côté de app.py, dans data/, models/ "
        "ou results/, ou importez-le dans la barre latérale."
    )


def fmt_int(number: int) -> str:
    return f"{number:,}".replace(",", " ")


# ============================================================
# 2. BARRE LATÉRALE
# ============================================================

st.sidebar.title("🤖 Bot Sessions")

page = st.sidebar.radio(
    "Navigation",
    [
        "📊 Vue d'ensemble",
        "🔍 Exploration",
        "🏆 Performances des modèles",
        "⚡ Prédiction en direct",
        "📂 Prédiction par lot",
        "🧩 Importance des variables",
        "🛡️ Robustesse",
    ],
)


# ------------------------------------------------------------
# Gestion des fichiers
# ------------------------------------------------------------

with st.sidebar.expander("📁 Fichiers et modèles", expanded=False):

    st.caption(
        "Importez les fichiers manquants si nécessaire."
    )

    labels = {
        "raw": "bot_sessions.csv",
        "train_m1": "train.csv",
        "test_m1": "test.csv",
        "train_m2": "train (1).csv",
        "test_m2": "test (1).csv",
        "results": "evaluation_results.csv",
    }

    for key, label in labels.items():

        status = "✅" if find_file(FILES[key]) else "❌"

        st.file_uploader(
            f"{status} {label}",
            type=["csv"],
            key=f"upload_{key}",
        )


# Chargement des datasets

raw = get_dataset("raw")

train1 = get_dataset("train_m1")
test1 = get_dataset("test_m1")

train2 = get_dataset("train_m2")
test2 = get_dataset("test_m2")

results = get_dataset("results")


# ------------------------------------------------------------
# Sélection des modèles
# ------------------------------------------------------------

with st.sidebar.expander("🧠 Modèles", expanded=True):

    st.caption(
        "Choisissez un modèle sauvegardé (.pkl ou .joblib)."
    )

    model_files = discover_models()

    options = (
        ["— Aucun / mode démo —"]
        + [str(path) for path in model_files]
    )

    def pick_model(title: str, key: str, expected: str):

        choice = st.selectbox(
            title,
            options,
            key=f"sel_{key}",
        )

        model = None
        source = None

        try:

            if choice != options[0]:
                model = load_model_path(choice)
                source = Path(choice).name

        except Exception as error:
            st.error(f"Impossible de charger le modèle : {error}")

        if model is not None:

            task = model_task(model)

            if task is not None and task != expected:
                st.warning(
                    "Ce modèle ne semble pas correspondre "
                    f"à la tâche attendue. Classes : "
                    f"{get_model_classes(model)}"
                )

        return model, source

    model1, src1 = pick_model(
        "Modèle 1 — bot / non-bot",
        "m1",
        "binary",
    )

    model2, src2 = pick_model(
        "Modèle 2 — profil de bot",
        "m2",
        "multi",
    )

    use_demo = st.checkbox(
        "Autoriser le mode démo",
        value=True,
    )


# ------------------------------------------------------------
# Mode démonstration
# ------------------------------------------------------------

demo1 = False
demo2 = False

if (
    model1 is None
    and use_demo
    and train1 is not None
    and set(FEATURES).issubset(train1.columns)
):
    model1 = train_demo_model(train1)
    src1 = "RandomForest démo"
    demo1 = True


if (
    model2 is None
    and use_demo
    and train2 is not None
    and set(FEATURES).issubset(train2.columns)
):
    model2 = train_demo_model(train2)
    src2 = "RandomForest démo"
    demo2 = True


# ============================================================
# 3. PAGE : VUE D'ENSEMBLE
# ============================================================

def page_overview():

    st.title("📊 Vue d'ensemble")

    st.markdown(
        """
        Bienvenue dans le tableau de bord de détection
        des agents automatisés sur le Web.

        Cette application permet d'explorer les sessions,
        de comparer les modèles et de tester des prédictions.
        """
    )

    if raw is None:

        missing_warning("bot_sessions.csv")

    else:

        n = len(raw)

        n_bot = (
            int((raw["label"] == 1).sum())
            if "label" in raw.columns
            else 0
        )

        n_non_bot = n - n_bot

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Sessions totales",
            fmt_int(n),
        )

        c2.metric(
            "Sessions bots",
            fmt_int(n_bot),
            f"{n_bot / n:.1%}" if n else "0%",
        )

        c3.metric(
            "Sessions non-bots",
            fmt_int(n_non_bot),
            f"{n_non_bot / n:.1%}" if n else "0%",
        )

        c4.metric(
            "Nombre de colonnes",
            raw.shape[1],
        )

        col_a, col_b = st.columns(2)

        if "label" in raw.columns:

            distribution = (
                raw["label"]
                .map({
                    0: "Non-bot",
                    1: "Bot",
                })
                .value_counts()
                .reset_index()
            )

            distribution.columns = [
                "Classe",
                "Sessions",
            ]

            col_a.plotly_chart(
                px.pie(
                    distribution,
                    names="Classe",
                    values="Sessions",
                    hole=0.45,
                    title="Répartition bots / non-bots",
                ),
                use_container_width=True,
            )

        if "profile" in raw.columns:

            bots = (
                raw[raw["label"] == 1]
                if "label" in raw.columns
                else raw
            )

            profiles = (
                bots["profile"]
                .value_counts()
                .reset_index()
            )

            profiles.columns = [
                "Profil",
                "Sessions",
            ]

            col_b.plotly_chart(
                px.bar(
                    profiles,
                    x="Profil",
                    y="Sessions",
                    color="Profil",
                    text_auto=True,
                    title="Répartition des profils de bots",
                ),
                use_container_width=True,
            )

    # --------------------------------------------------------
    # Découpage train / test
    # --------------------------------------------------------

    st.subheader("Découpage des données")

    cols = st.columns(4)

    splits = [
        ("Train M1", train1),
        ("Test M1", test1),
        ("Train M2", train2),
        ("Test M2", test2),
    ]

    for col, (name, df) in zip(cols, splits):

        col.metric(
            name,
            "—" if df is None else fmt_int(len(df)),
        )

    # --------------------------------------------------------
    # Distribution des cibles
    # --------------------------------------------------------

    st.subheader("Distribution des classes")

    c1, c2 = st.columns(2)

    for col, (name, df) in zip(
        [c1, c2],
        [
            ("Modèle 1", train1),
            ("Modèle 2", train2),
        ],
    ):

        if df is not None:

            target = df.columns[-1]

            distribution = (
                df[target]
                .value_counts()
                .reset_index()
            )

            distribution.columns = [
                target,
                "Sessions",
            ]

            distribution[target] = (
                distribution[target].astype(str)
            )

            col.plotly_chart(
                px.bar(
                    distribution,
                    x=target,
                    y="Sessions",
                    color=target,
                    text_auto=True,
                    title=f"{name} — distribution de {target}",
                ),
                use_container_width=True,
            )

    # --------------------------------------------------------
    # Résultats
    # --------------------------------------------------------

    st.subheader("Résultats globaux des modèles")

    if results is None:

        st.info(
            "Aucun fichier evaluation_results.csv trouvé. "
            "Lancez le script d'évaluation ou importez les résultats."
        )

    else:

        st.dataframe(
            results,
            use_container_width=True,
        )


# ============================================================
# 4. PAGE : EXPLORATION DES DONNÉES
# ============================================================

def page_explore():

    st.title("🔍 Exploration visuelle")

    datasets = {
        "bot_sessions.csv (brut)": raw,
        "train.csv (M1)": train1,
        "test.csv (M1)": test1,
        "train (1).csv (M2)": train2,
        "test (1).csv (M2)": test2,
    }

    available = {
        name: df
        for name, df in datasets.items()
        if df is not None
    }

    if not available:
        missing_warning("aucun jeu de données")
        return

    # --------------------------------------------------------
    # Sélection du dataset
    # --------------------------------------------------------

    c1, c2 = st.columns([2, 3])

    name = c1.selectbox(
        "Choisir un jeu de données",
        list(available.keys()),
    )

    df = available[name].copy()

    # --------------------------------------------------------
    # Filtres interactifs
    # --------------------------------------------------------

    filt_col = next(
        (
            column
            for column in ("label", "profile")
            if column in df.columns
        ),
        None,
    )

    if filt_col is not None and df[filt_col].nunique() <= 20:

        values = sorted(
            df[filt_col].dropna().astype(str).unique()
        )

        selected = c2.multiselect(
            f"Filtrer par {filt_col}",
            values,
            default=values,
        )

        df = df[
            df[filt_col].astype(str).isin(selected)
        ]

    if "profile" in df.columns and filt_col != "profile":

        profiles = sorted(
            df["profile"].dropna().astype(str).unique()
        )

        selected_profiles = st.multiselect(
            "Filtrer par profil",
            profiles,
            default=profiles,
        )

        df = df[
            df["profile"].astype(str).isin(selected_profiles)
            | df["profile"].isna()
        ]

    st.caption(
        f"{fmt_int(len(df))} lignes après filtrage"
    )

    if df.empty:
        st.warning("Aucune ligne ne correspond aux filtres.")
        return

    # --------------------------------------------------------
    # Identification des variables
    # --------------------------------------------------------

    num_cols = df.select_dtypes(
        include="number"
    ).columns.tolist()

    cat_cols = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if not num_cols:
        st.warning("Aucune variable numérique disponible.")
        return

    # --------------------------------------------------------
    # Onglets
    # --------------------------------------------------------

    tabs = st.tabs([
        "📋 Aperçu et statistiques",
        "❓ Valeurs manquantes",
        "📈 Distributions et KDE",
        "🏷️ Variables catégorielles",
        "⚖️ Comparaison par classe",
        "🔥 Corrélations",
    ])

    # ========================================================
    # ONGLET 1 : APERÇU ET STATISTIQUES
    # ========================================================

    with tabs[0]:

        st.subheader("Aperçu des données")

        st.dataframe(
            df.head(200),
            use_container_width=True,
        )

        st.subheader("Statistiques descriptives")

        st.dataframe(
            df[num_cols].describe().T,
            use_container_width=True,
        )

        st.subheader("Informations générales")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Nombre de lignes",
            fmt_int(len(df)),
        )

        c2.metric(
            "Nombre de colonnes",
            len(df.columns),
        )

        c3.metric(
            "Doublons",
            fmt_int(int(df.duplicated().sum())),
        )

    # ========================================================
    # ONGLET 2 : VALEURS MANQUANTES
    # ========================================================

    with tabs[1]:

        st.subheader("Analyse des valeurs manquantes")

        missing = df.isna().sum()

        missing_pct = (
            missing / len(df) * 100
        ).round(2)

        missing_df = pd.DataFrame({
            "Variable": missing.index,
            "Valeurs manquantes": missing.values,
            "Pourcentage (%)": missing_pct.values,
        })

        missing_df = missing_df.sort_values(
            "Pourcentage (%)",
            ascending=False,
        )

        total_missing = int(missing.sum())

        total_cells = df.size

        global_rate = (
            total_missing / total_cells * 100
            if total_cells > 0
            else 0
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Cellules manquantes",
            fmt_int(total_missing),
        )

        c2.metric(
            "Taux global",
            f"{global_rate:.2f}%",
        )

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True,
        )

        if total_missing == 0:

            st.success(
                "Aucune valeur manquante dans ce jeu de données."
            )

        else:

            fig = px.bar(
                missing_df,
                x="Variable",
                y="Pourcentage (%)",
                text_auto=".2f",
                title="Valeurs manquantes par variable",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    # ========================================================
    # ONGLET 3 : HISTOGRAMMES ET KDE
    # ========================================================

    with tabs[2]:

        st.subheader(
            "Distributions des variables numériques"
        )

        feature = st.selectbox(
            "Choisir une variable numérique",
            num_cols,
        )

        bins = st.slider(
            "Nombre de classes",
            min_value=10,
            max_value=100,
            value=40,
        )

        values = (
            df[feature]
            .dropna()
            .astype(float)
        )

        if values.empty:

            st.warning(
                "Cette variable ne contient aucune valeur exploitable."
            )

        else:

            fig = go.Figure()

            # Histogramme
            fig.add_trace(
                go.Histogram(
                    x=values,
                    nbinsx=bins,
                    name="Histogramme",
                    opacity=0.65,
                    histnorm="probability density",
                )
            )

            # Courbe KDE
            if len(values) > 1 and values.nunique() > 1:

                try:

                    kde = gaussian_kde(values)

                    x_range = np.linspace(
                        values.min(),
                        values.max(),
                        300,
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=x_range,
                            y=kde(x_range),
                            mode="lines",
                            name="Courbe KDE",
                        )
                    )

                except (
                    ValueError,
                    np.linalg.LinAlgError,
                ):

                    st.info(
                        "La courbe KDE ne peut pas être calculée "
                        "pour cette distribution."
                    )

            fig.update_layout(
                title=f"Histogramme et densité KDE de {feature}",
                xaxis_title=feature,
                yaxis_title="Densité",
                barmode="overlay",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Résumé de la variable")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Moyenne",
                f"{values.mean():.3f}",
            )

            c2.metric(
                "Médiane",
                f"{values.median():.3f}",
            )

            c3.metric(
                "Écart-type",
                f"{values.std():.3f}",
            )

    # ========================================================
    # ONGLET 4 : VARIABLES CATÉGORIELLES
    # ========================================================

    with tabs[3]:

        st.subheader(
            "Fréquences des variables catégorielles"
        )

        if not cat_cols:

            st.info(
                "Aucune variable catégorielle disponible "
                "dans ce jeu de données."
            )

        else:

            category = st.selectbox(
                "Choisir une variable catégorielle",
                cat_cols,
            )

            counts = (
                df[category]
                .fillna("Valeur manquante")
                .astype(str)
                .value_counts()
                .reset_index()
            )

            counts.columns = [
                "Catégorie",
                "Effectif",
            ]

            counts["Pourcentage (%)"] = (
                counts["Effectif"] / len(df) * 100
            ).round(2)

            fig = px.bar(
                counts,
                x="Catégorie",
                y="Effectif",
                color="Catégorie",
                text="Effectif",
                title=f"Fréquence des catégories de {category}",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.dataframe(
                counts,
                use_container_width=True,
                hide_index=True,
            )

    # ========================================================
    # ONGLET 5 : COMPARAISON PAR CLASSE
    # ========================================================

    with tabs[4]:

        st.subheader(
            "Comparaison des variables par classe"
        )

        possible_targets = [
            column
            for column in ("label", "profile")
            if (
                column in df.columns
                and df[column].nunique() <= 20
            )
        ]

        if not possible_targets:

            st.info(
                "Aucune variable cible catégorielle exploitable."
            )

        else:

            target = st.selectbox(
                "Variable de comparaison",
                possible_targets,
            )

            feature = st.selectbox(
                "Variable numérique à comparer",
                num_cols,
                key="comparison_feature",
            )

            plot_df = df.copy()

            plot_df[target] = (
                plot_df[target].astype(str)
            )

            fig = px.box(
                plot_df,
                x=target,
                y=feature,
                color=target,
                title=f"{feature} selon {target}",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            means = (
                df.groupby(target, observed=True)[num_cols]
                .mean()
                .round(3)
            )

            st.subheader("Moyennes par classe")

            st.dataframe(
                means,
                use_container_width=True,
            )

    # ========================================================
    # ONGLET 6 : CORRÉLATIONS
    # ========================================================

    with tabs[5]:

        st.subheader(
            "Matrice de corrélation"
        )

        corr = df[num_cols].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Corrélation entre les variables numériques",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# ============================================================
# 5. PAGE : ÉVALUATION DES MODÈLES
# ============================================================

def evaluate_block(
    title,
    model,
    source,
    demo,
    test_df,
    task,
):

    st.subheader(title)

    if model is None:

        st.info(
            "Aucun modèle chargé. "
            "Sélectionnez un modèle dans la barre latérale."
        )

        return None

    demo_note = (
        " — ⚠️ mode démo, non issu de votre pipeline"
        if demo
        else ""
    )

    st.caption(
        f"Modèle : **{source}**{demo_note}"
    )

    if test_df is None:

        missing_warning(
            "le jeu de test correspondant"
        )

        return None

    if not set(FEATURES).issubset(test_df.columns):

        st.error(
            "Le jeu de test ne contient pas "
            "les 11 variables attendues."
        )

        return None

    X, y = split_xy(test_df)

    try:

        y_pred = model.predict(X)

    except Exception as error:

        st.error(
            f"Échec de la prédiction : {error}"
        )

        st.caption(
            "Vérifiez que le modèle attend les mêmes variables "
            "et le même prétraitement."
        )

        return None

    metrics = compute_metrics(
        y,
        y_pred,
        task,
    )

    cols = st.columns(len(metrics))

    for col, (name, value) in zip(
        cols,
        metrics.items(),
    ):

        col.metric(
            name,
            f"{value:.4f}",
        )

    st.plotly_chart(
        plot_confusion(
            y,
            y_pred,
            "Matrice de confusion sur le jeu de test",
        ),
        use_container_width=True,
    )

    with st.expander("Voir les prédictions"):

        output = X.copy()

        output["réel"] = y.values
        output["prédit"] = y_pred

        output["correct"] = (
            output["réel"].astype(str)
            == output["prédit"].astype(str)
        )

        st.dataframe(
            output.head(500),
            use_container_width=True,
        )

    return metrics


def page_performance():

    st.title(
        "🏆 Performances et comparaison des modèles"
    )

    st.subheader(
        "Résultats sauvegardés"
    )

    if results is None:

        st.info(
            "Fichier evaluation_results.csv absent. "
            "Les métriques seront recalculées sur les jeux de test."
        )

    else:

        st.dataframe(
            results,
            use_container_width=True,
        )

        num = results.select_dtypes(
            include="number"
        ).columns.tolist()

        txt = results.select_dtypes(
            exclude="number"
        ).columns.tolist()

        if num and txt:

            long = results.melt(
                id_vars=txt[0],
                value_vars=num,
                var_name="Métrique",
                value_name="Score",
            )

            fig = px.bar(
                long,
                x=txt[0],
                y="Score",
                color="Métrique",
                barmode="group",
                title="Comparaison des modèles",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    tab1, tab2 = st.tabs([
        "Modèle 1 — bot / non-bot",
        "Modèle 2 — profil de bot",
    ])

    with tab1:

        evaluate_block(
            "Évaluation sur test.csv",
            model1,
            src1,
            demo1,
            test1,
            "binary",
        )

    with tab2:

        evaluate_block(
            "Évaluation sur test (1).csv",
            model2,
            src2,
            demo2,
            test2,
            "multi",
        )


# ============================================================
# 6. PAGE : PRÉDICTION EN DIRECT
# ============================================================

def init_inputs():

    for feature in FEATURES:

        key = f"in_{feature}"

        if key not in st.session_state:

            st.session_state[key] = RANGES[feature][2]


def apply_preset(name: str):

    for feature, value in PRESETS[name].items():

        if feature in INT_FEATURES:
            st.session_state[f"in_{feature}"] = int(value)

        else:
            st.session_state[f"in_{feature}"] = float(value)


def page_predict():

    st.title(
        "⚡ Prédiction interactive"
    )

    if model1 is None and model2 is None:

        st.warning(
            "Aucun modèle disponible. "
            "Chargez un modèle ou activez le mode démo."
        )

        return

    if demo1 or demo2:

        st.info(
            "Mode démo : les modèles utilisés sont des "
            "Random Forest entraînés à la volée sur les CSV."
        )

    init_inputs()

    st.markdown(
        "**Choisissez un scénario prédéfini ou saisissez "
        "les caractéristiques d'une session.**"
    )

    preset_cols = st.columns(len(PRESETS))

    for col, name in zip(preset_cols, PRESETS):

        col.button(
            name,
            on_click=apply_preset,
            args=(name,),
            use_container_width=True,
        )

    st.markdown("---")

    left, right = st.columns(2)

    values = {}

    for index, feature in enumerate(FEATURES):

        low, high, default = RANGES[feature]

        target_col = (
            left
            if index % 2 == 0
            else right
        )

        with target_col:

            if feature in INT_FEATURES:

                values[feature] = st.number_input(
                    feature,
                    min_value=int(low),
                    max_value=int(high),
                    step=1,
                    key=f"in_{feature}",
                )

            else:

                values[feature] = st.number_input(
                    feature,
                    min_value=float(low),
                    max_value=float(high),
                    step=0.01,
                    format="%.4f",
                    key=f"in_{feature}",
                )

    X = pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES,
    )

    with st.expander("Voir les données envoyées au modèle"):

        st.dataframe(
            X,
            use_container_width=True,
        )

    if st.button(
        "🚀 Lancer la prédiction",
        type="primary",
    ):

        c1, c2 = st.columns(2)

        try:

            # ----------------------------------------------
            # Modèle 1 : bot ou non-bot
            # ----------------------------------------------

            if model1 is not None:

                with c1:

                    st.subheader(
                        "Modèle 1 — Bot ou non-bot ?"
                    )

                    prediction = model1.predict(X)[0]

                    is_bot = str(prediction) == "1"

                    if is_bot:

                        st.error("🤖 BOT détecté")

                    else:

                        st.success("✅ NON-BOT")

                    if hasattr(model1, "predict_proba"):

                        classes = get_model_classes(model1)

                        if classes is not None:

                            class_names = [
                                str(value)
                                for value in classes
                            ]

                            probabilities = pd.Series(
                                model1.predict_proba(X)[0],
                                index=class_names,
                            )

                            bot_probability = float(
                                probabilities.get("1", 0.0)
                            )

                            st.metric(
                                "Probabilité bot",
                                f"{bot_probability:.1%}",
                            )

                            st.progress(
                                bot_probability
                            )

            # ----------------------------------------------
            # Modèle 2 : profil du bot
            # ----------------------------------------------

            show_profile = model1 is None or str(model1.predict(X)[0]) == "1"

            if model2 is not None and show_profile:

                with c2:

                    st.subheader(
                        "Modèle 2 — Profil de bot"
                    )

                    prediction2 = model2.predict(X)[0]

                    st.info(
                        f"Profil prédit : **{prediction2}**"
                    )

                    if hasattr(model2, "predict_proba"):

                        classes2 = get_model_classes(model2)

                        if classes2 is not None:

                            probabilities2 = pd.DataFrame({
                                "Profil": [
                                    str(value)
                                    for value in classes2
                                ],
                                "Probabilité": (
                                    model2.predict_proba(X)[0]
                                ),
                            })

                            fig = px.bar(
                                probabilities2,
                                x="Profil",
                                y="Probabilité",
                                color="Profil",
                                range_y=[0, 1],
                                title="Probabilités par profil",
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True,
                            )

                    st.caption(
                        "Le modèle 2 est pertinent principalement "
                        "lorsque la session est détectée comme bot."
                    )

        except Exception as error:

            st.error(
                f"Erreur de prédiction : {error}"
            )

            st.caption(
                "Vérifiez que le modèle attend exactement "
                "les 11 variables et le prétraitement attendu."
            )


# ============================================================
# 7. ROUTAGE DES PAGES
# ============================================================

PAGES = {
    "📊 Vue d'ensemble": page_overview,
    "🔍 Exploration": page_explore,
    "🏆 Performances des modèles": page_performance,
    "⚡ Prédiction en direct": page_predict,
    "📂 Prédiction par lot": lambda: page_batch(model1, model2, FEATURES),
    "🧩 Importance des variables": lambda: page_importance(model1, model2, FEATURES),  
    "🛡️ Robustesse": page_robustness,  
}

PAGES[page]()