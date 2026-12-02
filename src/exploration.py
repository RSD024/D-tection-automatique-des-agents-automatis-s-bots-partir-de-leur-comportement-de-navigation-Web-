
"""Analyse exploratoire et tests statistiques du dataset de bots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.stats import mannwhitneyu, kruskal

from feature_selection import (
    describe_model_inputs,
    detect_constant_columns,
    detect_integer_floats,
    high_correlation_pairs,
    skew_stats,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bot_sessions.csv"
FIGURES_DIR = ROOT / "results" / "figures"
RESULTS_DIR = ROOT / "results"

RATE_COLUMNS = [
    "path_repeat_ratio",
    "static_asset_ratio",
    "error_rate",
    "not_found_rate",
    "auth_failure_rate",
]

KEY_COLUMNS = [
    "request_count",
    "requests_per_minute",
    "interval_cv",
    "distinct_paths",
    "path_entropy",
]

sns.set_theme(style="whitegrid")


# ============================================================
# OUTILS GENERAUX
# ============================================================

def title(text: str) -> None:
    print("\n" + "_" * 60)
    print(text)
    print("_" * 60)


def save_figure(name: str, show: bool = False) -> None:
    """Enregistre une figure dans results/figures."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / f"{name}.png",
        dpi=150,
        bbox_inches="tight",
    )

    if show:
        plt.show()

    plt.close()


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le dataset original."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}"
        )

    return pd.read_csv(path)


def numeric_columns(df: pd.DataFrame) -> pd.Index:
    """Retourne les colonnes numériques hors cible."""

    return df.select_dtypes(
        include=np.number
    ).columns.drop("label", errors="ignore")


# ============================================================
# 1. ANALYSE GENERALE
# ============================================================

def overview(df: pd.DataFrame) -> None:

    title("1 - DIMENSIONS DU DATASET")

    print("Nombre de lignes   :", df.shape[0])
    print("Nombre de colonnes :", df.shape[1])

    title("2 - INFORMATIONS SUR LES COLONNES")

    information = pd.DataFrame({
        "Type": df.dtypes,
        "Valeurs_non_nulles": df.count(),
        "Valeurs_uniques": df.nunique(),
        "Valeurs_manquantes": df.isnull().sum(),
    })

    print(information)

    title("3 - APERCU DES DONNEES")

    print("\nPremières lignes :")
    print(df.head())

    print("\nDernières lignes :")
    print(df.tail())

    title("4 - STATISTIQUES DESCRIPTIVES")

    print(df.describe(include="all").T)

    title("5 - VALEURS MANQUANTES")

    missing = pd.DataFrame({
        "Nombre": df.isnull().sum(),
        "Pourcentage (%)": (
            df.isnull().mean() * 100
        ).round(2),
    })

    print(missing.sort_values(
        "Nombre",
        ascending=False,
    ))

    title("6 - DOUBLONS")

    print(
        "Nombre de lignes dupliquées :",
        df.duplicated().sum(),
    )


# ============================================================
# 2. VISUALISATIONS
# ============================================================

def plot_class_distribution(
    df: pd.DataFrame,
    show: bool = False,
) -> None:

    title("7 - DISTRIBUTION DES CLASSES")

    print(df["label"].value_counts())

    plt.figure(figsize=(7, 4))

    sns.countplot(
        data=df,
        x="label",
    )

    plt.title("Distribution des classes")
    plt.xlabel("Label")
    plt.ylabel("Nombre de sessions")

    save_figure("distribution_classes", show)


def plot_profile_distribution(
    df: pd.DataFrame,
    show: bool = False,
) -> None:

    title("8 - DISTRIBUTION DES PROFILS")

    print(df["profile"].value_counts())

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        y="profile",
        order=df["profile"].value_counts().index,
    )

    plt.title("Distribution des profils")
    plt.xlabel("Nombre de sessions")
    plt.ylabel("Profil")

    save_figure("distribution_profils", show)


def plot_numeric_distributions(
    df: pd.DataFrame,
    show: bool = False,
) -> None:

    columns = numeric_columns(df)

    df[columns].hist(
        figsize=(18, 14),
        bins=30,
        edgecolor="black",
    )

    plt.suptitle(
        "Distribution des variables numériques",
        fontsize=16,
    )

    save_figure(
        "distribution_variables_numeriques",
        show,
    )


def plot_correlation_matrix(
    df: pd.DataFrame,
    show: bool = False,
) -> None:

    title("9 - MATRICE DE CORRELATION")

    columns = numeric_columns(df).tolist() + ["label"]

    plt.figure(figsize=(14, 10))

    sns.heatmap(
        df[columns].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )

    plt.title("Matrice de corrélation")

    save_figure("matrice_correlation", show)


def summary(df: pd.DataFrame) -> None:

    title("SYNTHESE DU DATASET")

    print("Observations :", len(df))
    print("Variables :", df.shape[1])
    print("Valeurs manquantes :", df.isnull().sum().sum())
    print("Doublons :", df.duplicated().sum())
    print(
        "Colonnes numériques :",
        len(df.select_dtypes(include=np.number).columns),
    )
    print(
        "Colonnes catégorielles :",
        len(df.select_dtypes(include=["object", "string"]).columns),
    )


# ============================================================
# 3. ANALYSE DES TYPES
# ============================================================

def analyse_types(df: pd.DataFrame) -> None:

    title("01.1 - CONSTANTES, TYPES REELS ET QUASI-BINAIRES")

    print(
        "Colonnes constantes :",
        detect_constant_columns(df),
    )

    print("\nFloat contenant uniquement des entiers :")

    print(detect_integer_floats(df))

    print("\nVariables à deux valeurs :")

    for column in df.columns:

        if df[column].nunique() == 2:

            print(
                f"{column:25s} -> "
                f"{sorted(df[column].unique().tolist())}"
            )

    print("\nVariables discrètes :")

    for column in df.select_dtypes("number").columns:

        if 2 < df[column].nunique() <= 5:

            print(
                f"{column:25s} -> "
                f"{sorted(df[column].unique().tolist())}"
            )

    if "auth_failure_count" in df.columns:

        print("\nAuth failure par profil :")

        print(
            df.groupby("profile")[
                "auth_failure_count"
            ].describe()
        )


# ============================================================
# 4. DEPENDANCES FONCTIONNELLES
# ============================================================

def determine(
    data: pd.DataFrame,
    x: str,
    y: str,
) -> bool:
    """Vérifie si x détermine fonctionnellement y."""

    return bool(
        (
            data.groupby(x)[y].nunique(dropna=False) <= 1
        ).all()
    )


def analyse_dependencies(df: pd.DataFrame) -> None:

    title("01.2 - DEPENDANCES FONCTIONNELLES")

    for x, y in [
        ("profile", "label"),
        ("profile", "auth_failure_rate"),
    ]:

        if x in df.columns and y in df.columns:

            print(
                f"{x} -> {y} : {determine(df, x, y)}"
            )

            print(
                f"{y} -> {x} : {determine(df, y, x)}"
            )

    print("\nTableau profile / label :")

    print(pd.crosstab(
        df["profile"],
        df["label"],
    ))

    print("\nScan automatique :")

    constants = detect_constant_columns(df)

    candidates = [
        column
        for column in df.columns
        if (
            1 < df[column].nunique() <= 50
            and column not in constants
        )
    ]

    for x in candidates:

        for y in candidates:

            if x != y and determine(df, x, y):

                print(f"{x} -> {y}")


# ============================================================
# 5. ANALYSE DES REDONDANCES
# ============================================================

def analyse_redundancy(
    df: pd.DataFrame,
    threshold: float = 0.95,
) -> None:

    title("01.3 - REDONDANCES")

    constants = detect_constant_columns(df)

    columns = [
        column
        for column in df.select_dtypes("number").columns
        if column not in constants
    ]

    print("Colonnes identiques :")

    found = False

    for i, col_a in enumerate(columns):

        for col_b in columns[i + 1:]:

            if df[col_a].equals(df[col_b]):

                print(f"{col_a} == {col_b}")
                found = True

    if not found:
        print("Aucune colonne identique.")

    print("\nPaires fortement corrélées :")

    print(
        high_correlation_pairs(
            df[columns],
            threshold,
        ).round(3)
    )


# ============================================================
# 6. COHERENCE DES DONNEES
# ============================================================

def check_consistency(
    df: pd.DataFrame,
    eps: float = 1e-9,
) -> None:

    title("01.4 - COHERENCE LOGIQUE ET BORNES")

    verifications = {
        "taux hors [0,1]": (
            (df[RATE_COLUMNS] < 0)
            | (df[RATE_COLUMNS] > 1)
        ).any(axis=1).sum(),

        "request_count <= 0": (
            df["request_count"] <= 0
        ).sum(),

        "requests_per_minute <= 0": (
            df["requests_per_minute"] <= 0
        ).sum(),

        "interval_cv < 0": (
            df["interval_cv"] < 0
        ).sum(),

        "distinct_paths > request_count": (
            df["distinct_paths"] > df["request_count"]
        ).sum(),

        "auth_failure_count > request_count": (
            df["auth_failure_count"] > df["request_count"]
        ).sum(),

        "error_rate < auth_failure_rate": (
            df["error_rate"]
            < df["auth_failure_rate"] - eps
        ).sum(),

        "error_rate < not_found_rate": (
            df["error_rate"]
            < df["not_found_rate"] - eps
        ).sum(),

        "path_entropy < 0": (
            df["path_entropy"] < 0
        ).sum(),

        "path_entropy > log2(distinct_paths)": (
            df["path_entropy"]
            > np.log2(df["distinct_paths"]) + eps
        ).sum(),

        "distinct_depths > max_depth + 1": (
            df["distinct_depths"]
            > df["max_depth"] + 1
        ).sum(),
    }

    result = pd.DataFrame.from_dict(
        verifications,
        orient="index",
        columns=["violations"],
    )

    result["statut"] = np.where(
        result["violations"] == 0,
        "OK",
        "ANOMALIE",
    )

    print(result)

    negative_zero = (
        (df["path_entropy"] == 0)
        & np.signbit(df["path_entropy"])
    ).sum()

    print("\npath_entropy = -0.0 :", negative_zero)


# ============================================================
# 7. DISTRIBUTIONS ET OUTLIERS
# ============================================================

def taux_outliers(series: pd.Series) -> float:

    q1, q3 = series.quantile([0.25, 0.75])

    iqr = q3 - q1

    outliers = (
        (series < q1 - 1.5 * iqr)
        | (series > q3 + 1.5 * iqr)
    )

    return outliers.mean() * 100


def analyse_distributions(df: pd.DataFrame) -> None:

    title("01.5 - DISTRIBUTIONS PAR PROFIL ET OUTLIERS")

    print(
        df.groupby("profile")[KEY_COLUMNS]
        .agg(["min", "median", "max"])
        .round(2)
    )

    global_outliers = df[KEY_COLUMNS].apply(
        taux_outliers
    )

    profile_outliers = (
        df.groupby("profile")[KEY_COLUMNS]
        .agg(taux_outliers)
        .mean()
    )

    result = pd.DataFrame({
        "outliers_global_%": global_outliers,
        "outliers_moyenne_par_profil_%": profile_outliers,
    }).round(2)

    print("\nOutliers selon la règle IQR :")
    print(result)


# ============================================================
# 8. ASYMETRIE ET ECHELLES
# ============================================================

def analyse_skew(df: pd.DataFrame) -> None:

    title("01.6 - ASYMETRIE ET ECHELLES")

    excluded = (
        detect_constant_columns(df) + ["label"]
    )

    stats = skew_stats(
        df,
        exclude=excluded,
    )

    print(stats.round(3))

    print(
        "\nCandidates log1p :",
        stats.index[
            stats["log1p_candidate"]
        ].tolist(),
    )

    print(
        "\nRapport échelle max/min :",
        round(
            stats["std"].max() / stats["std"].min(),
            2,
        ),
    )


# ============================================================
# 9. CORRECTION DE HOLM
# ============================================================

def _holm_adjust(p_values) -> np.ndarray:
    """Correction de Holm des p-values."""

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    m = len(p_values)

    if m == 0:
        return np.array([])

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    sorted_adjusted = np.maximum.accumulate(
        (m - np.arange(m)) * sorted_p
    )

    adjusted = np.empty(m, dtype=float)

    adjusted[order] = np.minimum(
        sorted_adjusted,
        1.0,
    )

    return adjusted


# ============================================================
# 10. TEST STATISTIQUE MANN-WHITNEY ET KRUSKAL
# ============================================================

def analyse_statistical_tests(
    df: pd.DataFrame,
) -> None:

    title("01.8 - TESTS STATISTIQUES APPROFONDIS")

    alpha = 0.05
    alpha_corrige = alpha / 2

    # --------------------------------------------------------
    # TEST 1 : MANN-WHITNEY U
    # --------------------------------------------------------

    print("\nTEST 1 : MANN-WHITNEY U")

    humains = df.loc[
        df["label"] == 0,
        "requests_per_minute",
    ].dropna()

    bots = df.loc[
        df["label"] == 1,
        "requests_per_minute",
    ].dropna()

    print("Variable : requests_per_minute")

    print(
        "H0 : les distributions des deux groupes "
        "sont identiques."
    )

    print(
        "H1 : les distributions des deux groupes "
        "diffèrent."
    )

    if len(humains) > 0 and len(bots) > 0:

        statistic, p_value = mannwhitneyu(
            humains,
            bots,
            alternative="two-sided",
        )

        effect_size = (
            2 * statistic / (len(humains) * len(bots))
        ) - 1

        print("\nEffectif humains :", len(humains))
        print("Effectif bots :", len(bots))

        print(
            "Médiane humains :",
            round(humains.median(), 3),
        )

        print(
            "Médiane bots :",
            round(bots.median(), 3),
        )

        print("Statistique U :", statistic)
        print(f"P-value : {p_value:.3e}")

        print(
            "Taille d'effet rank-biserial :",
            round(effect_size, 4),
        )

        if p_value < alpha_corrige:
            print("Décision : rejet de H0.")
        else:
            print("Décision : H0 n'est pas rejetée.")

    else:

        print("Données insuffisantes.")

    # --------------------------------------------------------
    # TEST 2 : KRUSKAL-WALLIS
    # --------------------------------------------------------

    print("\nTEST 2 : KRUSKAL-WALLIS")

    groupes = {
        profil: groupe["path_entropy"].dropna()
        for profil, groupe in df.groupby("profile")
    }

    groupes = {
        nom: valeurs
        for nom, valeurs in groupes.items()
        if len(valeurs) > 0
    }

    print("Variable : path_entropy")
    print("Nombre de profils :", len(groupes))

    if len(groupes) >= 2:

        statistic, p_value = kruskal(
            *groupes.values()
        )

        n_total = sum(
            len(groupe)
            for groupe in groupes.values()
        )

        k = len(groupes)

        epsilon_squared = max(
            0,
            (statistic - k + 1) / (n_total - k),
        )

        print("Statistique H :", statistic)
        print(f"P-value : {p_value:.3e}")

        print(
            "Taille d'effet epsilon carré :",
            round(epsilon_squared, 4),
        )

        if p_value < alpha_corrige:

            print("Décision : rejet de H0.")

            print("\nCOMPARAISONS POST-HOC")

            names = list(groupes.keys())

            comparisons = []

            # Comparaisons deux à deux
            for i in range(len(names)):

                for j in range(i + 1, len(names)):

                    name_a = names[i]
                    name_b = names[j]

                    values_a = groupes[name_a]
                    values_b = groupes[name_b]

                    u_stat, p_pair = mannwhitneyu(
                        values_a,
                        values_b,
                        alternative="two-sided",
                    )

                    effect = (
                        2 * u_stat
                        / (len(values_a) * len(values_b))
                    ) - 1

                    comparisons.append({
                        "Profil A": name_a,
                        "Profil B": name_b,
                        "p-value": p_pair,
                        "effet_rank_biserial": effect,
                    })

            p_values = [
                item["p-value"]
                for item in comparisons
            ]

            adjusted_p = _holm_adjust(p_values)

            for item, p_adjusted in zip(
                comparisons,
                adjusted_p,
            ):

                item["p-value_Holm"] = p_adjusted

                item["Significatif"] = (
                    p_adjusted < alpha
                )

            results = pd.DataFrame(comparisons)

            results = results.sort_values(
                "p-value_Holm"
            )

            print(
                results.to_string(
                    index=False,
                    formatters={
                        "p-value": lambda x: f"{x:.3e}",
                        "p-value_Holm": lambda x: f"{x:.3e}",
                        "effet_rank_biserial": lambda x: f"{x:.3f}",
                    },
                )
            )

            RESULTS_DIR.mkdir(
                parents=True,
                exist_ok=True,
            )

            results.to_csv(
                RESULTS_DIR / "posthoc_kruskal_results.csv",
                index=False,
            )

            print(
                "\nFichier enregistré : "
                "results/posthoc_kruskal_results.csv"
            )

        else:

            print(
                "H0 n'est pas rejetée : "
                "aucune comparaison post-hoc nécessaire."
            )

    else:

        print("Nombre de groupes insuffisant.")

    print("\nSeuil initial :", alpha)

    print(
        "Seuil corrigé des deux tests principaux :",
        alpha_corrige,
    )

    print(
        "\nAttention : les tests supposent des observations "
        "indépendantes. Une différence statistique ne prouve "
        "pas une causalité."
    )


# ============================================================
# 11. DECISIONS DE PREPROCESSING
# ============================================================

def preprocessing_decisions(
    df: pd.DataFrame,
) -> None:

    title("01.7 - SYNTHESE ET DECISIONS DE PREPROCESSING")

    description = describe_model_inputs(df)

    print("\nMODELE 1 : BOT / NON-BOT")

    print(
        "Cible :",
        description["model1"]["target"],
    )

    print(
        "Colonnes à exclure :",
        description["model1"]["exclude"],
    )

    print(
        "Features :",
        description["features"],
    )

    print("\nMODELE 2 : PROFIL DU BOT")

    print(
        "Cible :",
        description["model2"]["target"],
    )

    print(
        "Colonnes à exclure :",
        description["model2"]["exclude"],
    )

    print("\nTypes à convertir :")

    print(description["int_columns"])

    print("\nTransformations log1p :")

    print(description["log1p"])

    print("\nStandardisation : après split, sur train seulement.")

    print("\nEvaluation :")

    print("- F1 macro")
    print("- Matrice de confusion")
    print("- Validation croisée")
    print("- Comparaison avec une baseline")
    print("- Analyse des variables potentiellement redondantes")


# ============================================================
# 12. PROGRAMME PRINCIPAL
# ============================================================

def main(show: bool = False) -> None:

    df = load_data()

    overview(df)

    plot_class_distribution(df, show)

    plot_profile_distribution(df, show)

    plot_numeric_distributions(df, show)

    plot_correlation_matrix(df, show)

    summary(df)

    analyse_types(df)

    analyse_dependencies(df)

    analyse_redundancy(df)

    check_consistency(df)

    analyse_distributions(df)

    analyse_skew(df)

    analyse_statistical_tests(df)

    preprocessing_decisions(df)


if __name__ == "__main__":
    main()
