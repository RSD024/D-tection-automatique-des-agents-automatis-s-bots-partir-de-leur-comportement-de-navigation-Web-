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

Les modèles présents dans le projet comprennent :

- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Naive Bayes

Les modèles supplémentaires et les méthodes d'optimisation seront documentés après leur intégration et leur validation.

## 7. Application interactive

L'application développée avec Streamlit propose plusieurs fonctionnalités :

- Présentation générale du projet.
- Exploration interactive des données.
- Visualisation et comparaison des performances des modèles.
- Test de prédictions à partir de nouvelles données.

## 8. Résultats expérimentaux

Cette section sera complétée avec les résultats obtenus après l'évaluation finale des modèles.

Les éléments présentés comprendront notamment :

- Les métriques de performance : Accuracy, Precision, Recall et F1-score.
- Les matrices de confusion.
- La comparaison des modèles.
- Les résultats de la validation croisée.
- Les résultats de l'optimisation des hyperparamètres.
- Les analyses et tests statistiques réalisés.

## 9. Organisation du groupe

| Code étudiant | Responsabilités | Contributions |
|---|---|---|
| siad024 | À compléter | À compléter |
| Membre 2 | À compléter | À compléter |
| Membre 3 | À compléter | À compléter |
| Membre 4 | À compléter | À compléter |
| Membre 5 | À compléter | À compléter |

## 10. Source des données

- Nom du dataset : À compléter
- Source : À compléter
- Nombre d'observations : À vérifier
- Nombre de variables : À vérifier
- Variable cible : À préciser

## 11. Technologies utilisées

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn
- Streamlit

## 12. Auteurs

Projet académique réalisé dans le cadre du module Data Mining.

Les membres du groupe sont identifiés par leurs codes étudiants dans ce dépôt.
