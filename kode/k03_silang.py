"""Validasi silang dengan jumlah lipatan yang berbeda."""

import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER]
m = make_pipeline(StandardScaler(), LogisticRegression())
s = cross_val_score(
    m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="f1"
)
print("F1 lima lipatan:", " ".join(f"{a:.3f}" for a in s))
print(f"rata-rata {s.mean():.3f}, simpangan {s.std(ddof=1):.3f}\n")
print("lipatan  dilatih  rata-rata F1  simpangan antarlipatan")
for k in (2, 5, 10, 20):
    s = cross_val_score(
        m, X, y, cv=StratifiedKFold(k, shuffle=True, random_state=0), scoring="f1"
    )
    print(f"{k:>5}{int(len(y)*(1-1/k)):>10}{s.mean():>13.3f}{s.std(ddof=1):>16.3f}")
