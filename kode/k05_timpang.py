"""Membandingkan cara menangani kelas yang jarang dan memilih ambang menurut biaya."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER].to_numpy(float)
rng = np.random.default_rng(0)
buang = np.flatnonzero(y == 1)
buang = rng.choice(buang, len(buang) - 230, replace=False)  # kelas dijadikan jarang
X, y = np.delete(X, buang, 0), np.delete(y, buang)
print(f"mahasiswa {len(y)}, putus kuliah {y.sum()} ({y.mean():.1%})\n")


def smote(X, y):
    """Titik baru diletakkan di antara satu contoh kelas jarang dan salah satu dari lima tetangganya."""
    M = X[y == 1]
    n = (y == 0).sum() - len(M)
    t = NearestNeighbors(n_neighbors=6).fit(M).kneighbors(M)[1][:, 1:]
    i = rng.integers(0, len(M), n)
    j = t[i, rng.integers(0, 5, n)]
    return (
        np.vstack([X, M[i] + rng.random((n, 1)) * (M[j] - M[i])]),
        np.r_[y, np.ones(n, int)],
    )


P = {k: np.zeros(len(y)) for k in ("apa adanya", "bobot kelas", "SMOTE")}
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    s = StandardScaler().fit(X[a])
    A, B = s.transform(X[a]), s.transform(X[b])
    m = LogisticRegression(max_iter=1000)
    P["apa adanya"][b] = m.fit(A, y[a]).predict_proba(B)[:, 1]
    P["bobot kelas"][b] = (
        LogisticRegression(max_iter=1000, class_weight="balanced")
        .fit(A, y[a])
        .predict_proba(B)[:, 1]
    )
    P["SMOTE"][b] = m.fit(*smote(A, y[a])).predict_proba(B)[:, 1]
print("cara          presisi  recall   ROC-AUC   PR-AUC   Brier")
for k, p in P.items():
    print(
        f"{k:<13}{precision_score(y, p > .5):>8.3f}"
        f"{recall_score(y, p > .5):>8.3f}{roc_auc_score(y, p):>10.3f}"
        f"{average_precision_score(y, p):>9.3f}{brier_score_loss(y, p):>8.3f}"
    )
p = P["apa adanya"]
print("\nbiaya melewatkan 10, biaya salah panggil 1; ambang teori 1/(1+10) = 0.091")
for t in (0.5, 0.3, 0.2, 0.091, 0.05):
    q = p > t
    fn, fp = ((~q) & (y == 1)).sum(), (q & (y == 0)).sum()
    print(
        f"ambang {t:<6} dipanggil {q.sum():>4}  terlewat {fn:>3}  salah "
        f"panggil {fp:>4}  biaya {10*fn+fp:>5}"
    )
