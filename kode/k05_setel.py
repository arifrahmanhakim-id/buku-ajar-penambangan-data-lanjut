"""Mencari parameter SVM dengan kisi dan secara acak pada anggaran yang sama."""

import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
Xl, Xu, yl, yu = train_test_split(
    X[ANGKA + BINER], y, test_size=0.25, stratify=y, random_state=0
)
pipa = make_pipeline(StandardScaler(), SVC())
cv = StratifiedKFold(3, shuffle=True, random_state=0)
a = GridSearchCV(
    pipa,
    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]},
    cv=cv,
    scoring="f1",
).fit(Xl, yl)
b = RandomizedSearchCV(
    pipa,
    {"svc__C": loguniform(0.1, 100), "svc__gamma": loguniform(0.001, 0.1)},
    n_iter=12,
    cv=cv,
    scoring="f1",
    random_state=0,
).fit(Xl, yl)
print("F1 validasi pada kisi\n   C     gamma 0.001   0.01    0.1")
N = a.cv_results_["mean_test_score"].reshape(4, 3)
for c, r in zip((0.1, 1, 10, 100), N):
    print(f"{c:>5}" + f"{r[0]:>14.3f}{r[1]:>8.3f}{r[2]:>7.3f}")
for n, m in (
    ("bawaan", pipa.fit(Xl, yl)),
    ("kisi, 12 calon", a),
    ("acak, 12 calon", b),
):
    print(
        f"{n:<16} F1 uji {f1_score(yu, m.predict(Xu)):.3f}"
        + (
            ""
            if m is pipa
            else f"   C={m.best_params_['svc__C']:.3g}, gamma={m.best_params_['svc__gamma']:.3g}"
        )
    )
