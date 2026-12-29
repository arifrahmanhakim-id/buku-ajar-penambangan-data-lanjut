"""Contoh Tugas 1: daftar mahasiswa yang perlu didampingi sesudah semester pertama."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER]
Xl, Xu, yl, yu = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
calon = {
    "regresi logistik": make_pipeline(StandardScaler(), LogisticRegression()),
    "random forest": RandomForestClassifier(
        300, min_samples_leaf=3, random_state=0
    ),
}
print("1. memilih model dengan validasi silang pada data latih (PR-AUC)")
cv = StratifiedKFold(5, shuffle=True, random_state=0)
nilai = {
    n: cross_val_score(m, Xl, yl, cv=cv, scoring="average_precision").mean()
    for n, m in calon.items()
}
for n, v in nilai.items():
    print(f"   {n:<18}{v:.3f}")
pilih = max(nilai, key=nilai.get)
m = calon[pilih].fit(Xl, yl)
p = m.predict_proba(Xu)[:, 1]
print(
    f"2. {pilih} pada data uji: ROC-AUC {roc_auc_score(yu, p):.3f}, PR-AUC "
    f"{average_precision_score(yu, p):.3f}"
)
print("3. bila pembimbing hanya sanggup menemui sebagian mahasiswa")
urut = np.argsort(-p, kind="stable")
for n in (50, 100, 200, 300):
    k = yu[urut[:n]].sum()
    print(
        f"   {n:>3} teratas: {k:>3} benar putus kuliah, presisi {k/n:.2f}, "
        f"recall {k/yu.sum():.2f}, lift {k/n/yu.mean():.2f}"
    )
r = permutation_importance(
    m, Xu, yu, scoring="average_precision", n_repeats=10, random_state=0
).importances_mean
print(
    "4. penurunan PR-AUC bila kolom diacak\n  ",
    ", ".join(f"{X.columns[i]} {r[i]:.3f}" for i in np.argsort(-r)[:4]),
)
print("5. recall pada 300 teratas menurut kelompok")
d = np.zeros(len(yu), bool)
d[urut[:300]] = True
for n, g in {
    "perempuan": Xu.laki_laki == 0,
    "laki-laki": Xu.laki_laki == 1,
    "usia < 25": Xu.usia < 25,
    "usia >= 25": Xu.usia >= 25,
}.items():
    g = g.to_numpy()
    print(
        f"   {n:<11} mahasiswa {g.sum():>4}, putus kuliah {yu[g].mean():.0%}, "
        f"ditemukan {d[g & (yu == 1)].mean():.2f}"
    )
