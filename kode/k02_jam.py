"""Membandingkan empat cara menyajikan jam kepada model linear."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from data_buku import udara

d = udara()[["O3"]].dropna()
jam = d.index.hour.to_numpy()
latih = d.index < "2016-03-01"
s = 2 * np.pi * jam / 24
C = {
    "tanpa jam": np.zeros((len(d), 1)),
    "jam sebagai angka": jam[:, None],
    "sinus dan kosinus": np.column_stack([np.sin(s), np.cos(s)]),
    "24 kolom biner": pd.get_dummies(jam).to_numpy(float),
}
print(f"latih {latih.sum()} jam, uji {(~latih).sum()} jam\n")
print("penyajian            kolom     MAE      R2")
for n, X in C.items():
    p = LinearRegression().fit(X[latih], d.O3[latih]).predict(X[~latih])
    print(
        f"{n:<20}{X.shape[1]:>5}{mean_absolute_error(d.O3[~latih], p):>9.1f}"
        f"{r2_score(d.O3[~latih], p):>8.3f}"
    )
r = d.O3.groupby(jam).mean()
print("\nrata-rata ozon", ", ".join(f"pukul {j} = {r[j]:.0f}" for j in (0, 6, 15, 23)))
t = lambda j: np.array([np.sin(2 * np.pi * j / 24), np.cos(2 * np.pi * j / 24)])
for a, b in ((23, 0), (0, 1), (0, 12)):
    print(f"jarak pukul {a} ke {b}: {np.linalg.norm(t(a) - t(b)):.2f}")
