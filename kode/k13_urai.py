"""Mengurai deret ozon harian dan memeriksa autokorelasinya."""

import numpy as np
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller
from data_buku import udara

y = udara()["O3"].resample("D").mean().interpolate()
print(f"{len(y)} hari, rata-rata {y.mean():.1f}")
r = STL(y, period=365, robust=True).fit()
print(
    "rentang musiman per bulan:",
    " ".join(f"{v:.0f}" for v in r.seasonal.groupby(y.index.month).mean()),
)
print(
    f"kekuatan musiman "
    f"{max(0, 1 - r.resid.var() / (r.seasonal + r.resid).var()):.2f}, kekuatan "
    f"tren {max(0, 1 - r.resid.var() / (r.trend + r.resid).var()):.2f}"
)
print("\njeda (hari)     1     2     7    30   182   365")
a, b = acf(y, nlags=365), acf(y.diff().dropna(), nlags=365)
print("asli       " + "".join(f"{a[k]:>6.2f}" for k in (1, 2, 7, 30, 182, 365)))
print("selisih    " + "".join(f"{b[k]:>6.2f}" for k in (1, 2, 7, 30, 182, 365)))
print(
    f"\nuji ADF, nilai p deret asli {adfuller(y)[1]:.3f}, deret selisih "
    f"{adfuller(y.diff().dropna())[1]:.3f}"
)
