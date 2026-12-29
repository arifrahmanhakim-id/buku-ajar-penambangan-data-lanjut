"""Menghitung selang kepercayaan skor dan selisih dua model dengan bootstrap."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
a, b, c, e = train_test_split(
    X[ANGKA + BINER], y, stratify=y, test_size=0.25, random_state=0
)
P = {
    "regresi logistik": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "random forest": RandomForestClassifier(300, random_state=0),
}
P = {n: m.fit(a, c).predict_proba(b)[:, 1] for n, m in P.items()}
rng = np.random.default_rng(0)
for n in (100, 400, len(e)):
    pilih = rng.choice(len(e), n, replace=False)
    U = []
    for _ in range(2000):
        i = rng.choice(pilih, n)
        U.append([roc_auc_score(e[i], p[i]) for p in P.values()])
    U = np.array(U)
    print(f"data uji {n} mahasiswa")
    for (nama, p), u in zip(P.items(), U.T):
        lo, hi = np.percentile(u, [2.5, 97.5])
        s = roc_auc_score(e[pilih], p[pilih])
        print(f"  {nama:<18}{s:.3f}  selang 95% {lo:.3f} sampai {hi:.3f}")
    u = U[:, 1] - U[:, 0]
    lo, hi = np.percentile(u, [2.5, 97.5])
    print(f"  {'selisih':<18}{u.mean():+.3f}  selang 95% {lo:+.3f} sampai {hi:+.3f}")
