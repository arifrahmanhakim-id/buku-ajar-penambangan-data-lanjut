"""Meringkas enam kolom pencemar dan cuaca dengan PCA."""

import numpy as np
from data_buku import udara

K = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
d = udara()[K].dropna()
Z = (d - d.mean()) / d.std(ddof=0)
nilai, V = np.linalg.eigh(np.cov(Z.T, ddof=0))
nilai, V = nilai[::-1], V[:, ::-1]
V *= np.sign(V.sum(0))
print(
    "korelasi PM2.5 dengan PM10",
    f"{Z['PM2.5'].corr(Z['PM10']):.2f}",
    "dan CO",
    f"{Z['PM2.5'].corr(Z['CO']):.2f}\n",
)
print("komponen   ragam   bagian  kumulatif")
for i, a in enumerate(nilai):
    print(f"{i+1:>5}{a:>11.2f}{a/6:>9.1%}{nilai[:i+1].sum()/6:>10.1%}")
print("\nbobot       " + "".join(f"{k:>8}" for k in K))
for i in range(2):
    print(f"komponen {i+1}  " + "".join(f"{v:>8.2f}" for v in V[:, i]))
