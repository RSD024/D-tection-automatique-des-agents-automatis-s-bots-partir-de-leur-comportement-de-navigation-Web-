"""Clustering : K-Means, K-Medoids, AGNES et DIANA, comparés sur un échantillon.

La colonne label (et profile) ne sert qu'à l'évaluation (ARI).
Usage : python src/clustering.py
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             pairwise_distances, silhouette_score)
from sklearn.preprocessing import StandardScaler

from preprocessing import ROOT


def k_medoids(D, k, iterations=100, seed=42):
    """Version alternée (assignation puis mise à jour des médoïdes)."""
    rng = np.random.default_rng(seed)
    medoids = [int(D.sum(axis=1).argmin())]
    while len(medoids) < k:
        nearest = D[:, medoids].min(axis=1) ** 2
        medoids.append(int(rng.choice(len(D), p=nearest / nearest.sum())))
    medoids = np.array(medoids)
    for _ in range(iterations):
        labels = D[:, medoids].argmin(axis=1)
        new = medoids.copy()
        for c in range(k):
            members = np.flatnonzero(labels == c)
            if len(members):
                new[c] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
        if np.array_equal(new, medoids):
            break
        medoids = new
    return D[:, medoids].argmin(axis=1)


def diana(D, k):
    """Hiérarchie descendante : on divise le groupe de plus grand diamètre."""
    clusters = [np.arange(len(D))]
    while len(clusters) < k:
        target = max(range(len(clusters)), key=lambda i: D[np.ix_(clusters[i], clusters[i])].max())
        rest = list(clusters.pop(target))
        first = int(D[np.ix_(rest, rest)].mean(axis=1).argmax())
        splinter = [rest.pop(first)]
        while len(rest) > 1:
            own = D[np.ix_(rest, rest)].sum(axis=1) / (len(rest) - 1)
            gain = own - D[np.ix_(rest, splinter)].mean(axis=1)
            best = int(gain.argmax())
            if gain[best] <= 0:
                break
            splinter.append(rest.pop(best))
        clusters += [np.array(splinter), np.array(rest)]
    labels = np.empty(len(D), dtype=int)
    for i, members in enumerate(clusters):
        labels[members] = i
    return labels


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "bot_sessions.csv")
    features = pd.read_csv(ROOT / "data" / "processed" / "modele1" / "train.csv", nrows=1).columns[:-1]
    sample = raw.sample(1500, random_state=42).reset_index(drop=True)
    values = sample[features].copy()
    for column in ["request_count", "distinct_paths", "requests_per_minute"]:
        if column in values:
            values[column] = np.log1p(values[column])
    X = StandardScaler().fit_transform(values)
    D = pairwise_distances(X)

    rows = []
    for k in range(2, 11):
        results = {
            "K-Means++": KMeans(k, n_init=10, random_state=42).fit_predict(X),
            "K-Medoids": k_medoids(D, k),
            "AGNES (Ward)": AgglomerativeClustering(k).fit_predict(X),
            "DIANA": diana(D, k),
        }
        for name, labels in results.items():
            rows.append({
                "method": name, "k": k,
                "silhouette": silhouette_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
                "ari_label": adjusted_rand_score(sample["label"], labels),
                "ari_profile": adjusted_rand_score(sample["profile"], labels),
            })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "clustering_results.csv", index=False)
    print(out[out.k.isin([2, 8])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
