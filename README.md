# Détection automatique des bots à partir de leur comportement de navigation Web

## 1. Présentation du projet

Ce projet a pour objectif de détecter automatiquement les agents automatisés (bots) à partir de leurs comportements de navigation sur le Web.

L'approche repose sur l'analyse des caractéristiques des sessions de navigation et l'utilisation d'algorithmes de Machine Learning afin de distinguer les comportements humains des comportements automatisés.

Le projet comprend une phase d'exploration et de préparation des données, une phase de modélisation et d'évaluation, ainsi qu'une application interactive permettant de consulter les résultats et de tester des prédictions.

## 2. Objectifs

- Explorer et comprendre le jeu de données.
- Préparer les données pour leur utilisation par les modèles.
- Analyser les relations entre les variables.
- Entraîner plusieurs modèles de classification.
- Comparer les performances des modèles à l'aide de métriques adaptées.
- Évaluer la capacité de généralisation des modèles.
- Développer une application interactive avec Streamlit.

## 3. Structure du projet

```text
├── data/                  # Jeux de données
├── models/                # Modèles sauvegardés
├── notebooks/             # Notebooks d'exploration
├── results/               # Résultats et visualisations
├── src/
│   ├── models/            # Implémentations des modèles
│   ├── preprocessing.py   # Prétraitement des données
│   ├── exploration.py     # Analyse exploratoire
│   ├── evaluation.py      # Évaluation des modèles
│   ├── cross_validation.py# Validation croisée
│   └── feature_selection.py # Sélection des variables
├── app.py                 # Application Streamlit
├── requirements.txt       # Dépendances Python
└── README.md              # Documentation du projet
```

## 4. Installation et exécution

### Prérequis

- Python 3
- Git
- pip

### Cloner le dépôt

```bash
git clone https://github.com/RSD024/D-tection-automatique-des-agents-automatis-s-bots-partir-de-leur-comportement-de-navigation-Web-.git
```

### Accéder au projet

```bash
cd D-tection-automatique-des-agents-automatis-s-bots-partir-de-leur-comportement-de-navigation-Web-
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

### Lancer l'application

```bash
streamlit run app.py
```

## 5. Méthodologie

Le travail est organisé en plusieurs étapes :

1. **Exploration des données :** étude des variables, des distributions et des valeurs manquantes.
2. **Prétraitement :** préparation des données avant l'entraînement.
3. **Modélisation :** entraînement et comparaison de plusieurs algorithmes.
4. **Validation :** utilisation de la validation croisée pour évaluer la stabilité des modèles.
5. **Évaluation :** comparaison des résultats à l'aide de métriques de classification.
6. **Application :** présentation interactive des données, des performances et des prédictions.

## 6. Modèles étudiés

Les algorithmes de classification évalués sont :

- Zero-R (modèle de référence)
- Decision Tree
- Random Forest
- Random Forest Optimized (GridSearchCV)
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Naive Bayes
- Support Vector Machine (SVM)

L'optimisation des hyperparamètres et la validation croisée imbriquée sont utilisées pour évaluer les modèles.

## 7. Application interactive

L'application développée avec Streamlit propose plusieurs fonctionnalités :

- Présentation générale du projet.
- Exploration interactive des données.
- Visualisation et comparaison des performances des modèles.
- Test de prédictions à partir de nouvelles données.

## 8. Résultats expérimentaux

### 8.1 Évaluation par validation croisée

Les modèles ont été évalués avec une validation croisée stratifiée à 5 plis. Les performances sont présentées sous forme de moyenne et d'écart-type.

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Random Forest Optimized (Nested CV) | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| SVM | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Decision Tree | 0.9999 ± 0.0002 | 0.9999 ± 0.0002 | 0.9999 ± 0.0002 | 0.9999 ± 0.0002 |
| KNN | 0.9994 ± 0.0004 | 0.9994 ± 0.0004 | 0.9994 ± 0.0004 | 0.9994 ± 0.0004 |
| Logistic Regression | 0.9983 ± 0.0005 | 0.9983 ± 0.0005 | 0.9983 ± 0.0005 | 0.9983 ± 0.0005 |
| Naive Bayes | 0.9481 ± 0.0016 | 0.9538 ± 0.0013 | 0.9481 ± 0.0016 | 0.9484 ± 0.0016 |
| Zero-R | 0.5833 ± 0.0000 | 0.3403 ± 0.0000 | 0.5833 ± 0.0000 | 0.4298 ± 0.0000 |

### 8.2 Optimisation des hyperparamètres

Une recherche par grille (GridSearchCV) a été utilisée pour optimiser le modèle Random Forest. Une validation croisée imbriquée (Nested Cross-Validation) a également été mise en place afin d'évaluer les performances tout en séparant la sélection des hyperparamètres de l'évaluation.

### 8.3 Analyses statistiques

Des analyses statistiques ont été réalisées pour étudier les différences de comportement entre les classes et les profils de navigation. Elles comprennent notamment le test de Mann-Whitney et le test de Kruskal-Wallis, complétés par des comparaisons post-hoc.

### 8.4 Interprétation

Les résultats montrent des performances très élevées pour plusieurs modèles. Zero-R sert de référence et permet de constater le gain obtenu par les modèles entraînés.

Ces scores doivent être interprétés avec prudence et replacés dans le contexte du jeu de données. Des performances proches de 100 % justifient notamment une vérification approfondie des variables explicatives et de la capacité de généralisation sur des données indépendantes.

### 8.5 Robustesse et limites

| Scénario (modèle 1, Random Forest) | Bots détectés | Faux positifs |
|---|---:|---:|
| Référence | 100 % | 0 % |
| Bruit modéré (0,3) | 96,8 % | 8,6 % |
| Fort bruit (0,5) | 92,6 % | 20,5 % |

Détection d'un profil absent de l'entraînement : `headless_browser` 0 %,
`polite_scraper` 66 %, `brute_force` 87 %, `scanner` et `scraper` 100 %.

**Limites :** la provenance des données n'est pas documentée. Les scores
proches de 100 % ne garantissent pas la détection de nouveaux types de bots.

#### Pourquoi des scores proches de 100 % ?

Sur nos données, les profils connus sont très faciles à distinguer. Nous avons
donc testé la robustesse : quand le profil `headless_browser` est absent de
l'entraînement, aucune de ses sessions n'est détectée. Nos scores ne
garantissent donc pas la détection de nouveaux types de bots.

### 8.6 Reproduire les résultats

```bash
python src/preprocessing.py
python src/train.py
python src/robustness.py
pytest tests/test_current.py tests/test_batch.py
```
## 9. Organisation du groupe

| Code étudiant / GitHub | Rôle |
|---|---|
| SIAD05 | Chef d'équipe (Leader) |
| RSD024 | Membre |
| SIAD13 | Membre |
| SIAD06 | Membre |
| SIAD24 | Membre |

## 10. Source des données
Nom du dataset : Bot Sessions

Fichier : data/bot_sessions.csv

Source : Fichier de données fourni dans le projet (provenance externe non documentée).

Nombre d'observations : 30 000

Nombre de variables : 17

Variable cible principale : label

Variable descriptive des profils : profile

Le jeu de données permet de distinguer les sessions humaines des sessions automatisées à partir de leur comportement de navigation Web.

## 11. Technologies utilisées

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn
- Streamlit

## 12. Auteurs

Projet académique réalisé en groupe dans le cadre du module Data Mining.

Membres du groupe :

SIAD05

RSD024

SIAD13

SIAD06

SIAD24
