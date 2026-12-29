"""Citra sebagai matriks, pengenalan angka tulisan tangan, dan gerak pada video buatan."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

d = load_digits()
print(
    "satu citra",
    d.images[0].shape,
    "dijadikan",
    d.data.shape[1],
    "angka;",
    len(d.data),
    "citra",
)
print(
    f"klasifikasi SVM, akurasi "
    f"{cross_val_score(SVC(), d.data, d.target, cv=5).mean():.3f}"
)
print(
    f"klasterisasi k-means tanpa label, Rand disesuaikan "
    f"{adjusted_rand_score(d.target, KMeans(10, n_init=10, random_state=0).fit_predict(d.data)):.3f}"
)
c = np.array([[10, 10, 80, 80]] * 4)
tepi = np.abs(c[:, 2:] - c[:, :-2])
print("\ntepi mendatar pada baris [10 10 80 80]:", tepi[0])
rng = np.random.default_rng(0)
V = np.full((6, 20, 30), 50.0) + rng.normal(0, 3, (6, 20, 30))
for t in range(6):
    V[t, 8:12, 3 + 4 * t : 7 + 4 * t] += 120
latar = np.median(V, 0)
print(
    "pusat benda pada setiap bingkai:",
    " ".join(
        f"{np.nonzero(np.abs(V[t] - latar) > 40)[1].mean():.1f}" for t in range(6)
    ),
    "(kolom)",
)
