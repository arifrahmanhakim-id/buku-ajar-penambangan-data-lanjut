"""Menyusun pipeline prapemrosesan dan menunjukkan akibat memilih fitur sebelum data dibagi."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_buku import ANGKA, BINER, KATEGORI, putus_kuliah

X, y = putus_kuliah()
lipat = StratifiedKFold(5, shuffle=True, random_state=0)
siap = ColumnTransformer(
    [
        (
            "angka",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            ANGKA,
        ),
        (
            "kategori",
            OneHotEncoder(handle_unknown="ignore", min_frequency=20),
            KATEGORI,
        ),
    ],
    remainder="passthrough",
)
pipa = make_pipeline(siap, LogisticRegression(max_iter=2000))
print("kolom sebelum", X.shape[1], "dan sesudah", siap.fit_transform(X).shape[1])
print(
    "tanpa kategori  F1",
    f"{cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X[ANGKA + BINER], y, cv=lipat, scoring='f1').mean():.3f}",
)
print(
    "dengan kategori F1",
    f"{cross_val_score(pipa, X, y, cv=lipat, scoring='f1').mean():.3f}",
)

rng = np.random.default_rng(0)
A = rng.normal(size=(100, 2000))
b = np.repeat([0, 1], 50)
salah = cross_val_score(
    LogisticRegression(),
    SelectKBest(f_classif, k=20).fit_transform(A, b),
    b,
    cv=lipat,
)
benar = cross_val_score(
    make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()),
    A,
    b,
    cv=lipat,
)
print("\n2.000 kolom acak tanpa hubungan dengan kelas, akurasi yang wajar 0.50")
print(f"fitur dipilih sebelum data dibagi    {salah.mean():.2f}")
print(f"fitur dipilih di dalam setiap lipatan {benar.mean():.2f}")
