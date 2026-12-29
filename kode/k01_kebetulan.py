"""Menunjukkan pola yang muncul kebetulan ketika banyak kolom acak diperiksa."""

import numpy as np
from data_buku import mahasiswa

d = mahasiswa()
y = (d.Target == "Dropout").to_numpy()
rng = np.random.default_rng(0)
a = rng.choice(len(y), 200, replace=False)
b = np.setdiff1d(np.arange(len(y)), a)
print("kolom acak   lolos |r|>0,14   r terkuat   r kolom itu di data lain")
for m in (1, 20, 200, 2000):
    X = rng.normal(size=(len(y), m))
    r = np.array([np.corrcoef(X[a, j], y[a])[0, 1] for j in range(m)])
    j = np.abs(r).argmax()
    ulang = np.corrcoef(X[b, j], y[b])[0, 1]
    print(f"{m:>10}{(np.abs(r) > 0.14).sum():>14}{r[j]:>14.3f}{ulang:>15.3f}")
z = d.mk_lulus.to_numpy()
print(
    f"\nmata kuliah lulus: r = {np.corrcoef(z[a], y[a])[0, 1]:.3f} pada 200 "
    f"mahasiswa, {np.corrcoef(z[b], y[b])[0, 1]:.3f} pada data lain"
)
