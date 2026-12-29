"""Menguji lima cara klasterisasi pada tiga bentuk data buatan."""

import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

A, a = make_blobs(
    600, centers=[[0, 0], [5, 0], [2.5, 4]], cluster_std=0.7, random_state=1
)
B, b = make_moons(600, noise=0.06, random_state=1)
B = B * 3
C, c = make_blobs(
    600, centers=[[0, 0], [0, 4], [0, 8]], cluster_std=0.6, random_state=1
)
C = C @ np.array([[4, 0.0], [0, 1]])
print("indeks Rand yang disesuaikan, 1 = sama persis dengan kelompok aslinya\n")
print(f"{'cara':<14}{'bulat':>8}{'sabit':>8}{'lonjong':>9}")
for nama, buat in {
    "k-means": lambda k: KMeans(k, n_init=10, random_state=0),
    "Ward": lambda k: AgglomerativeClustering(k),
    "Gaussian": lambda k: GaussianMixture(k, n_init=5, random_state=0),
    "DBSCAN": lambda k: DBSCAN(eps=0.6, min_samples=5),
    "HDBSCAN": lambda k: HDBSCAN(min_cluster_size=30),
}.items():
    print(
        f"{nama:<14}"
        + "".join(
            f"{adjusted_rand_score(t, buat(k).fit_predict(X)):>{w}.2f}"
            for X, t, k, w in ((A, a, 3, 8), (B, b, 2, 8), (C, c, 3, 9))
        )
    )
