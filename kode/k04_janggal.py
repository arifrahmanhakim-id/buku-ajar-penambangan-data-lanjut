"""Mencari baris janggal dengan nilai z, LOF, dan isolation forest."""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from data_buku import udara

K = ["PM2.5", "PM10", "NO2", "CO", "O3", "TEMP"]
d = udara()[K].dropna().sample(4000, random_state=0)
rng = np.random.default_rng(0)
A = np.log1p(d[K[:5]]).assign(TEMP=d.TEMP).to_numpy()
Z = StandardScaler().fit_transform(A)
n = 80
tukar = np.column_stack([rng.permutation(k)[:n] for k in Z.T])
galat = Z[rng.choice(len(Z), n)].copy()
galat[np.arange(n), rng.integers(0, 6, n)] = rng.choice([-6, 6], n)
print("jenis kejanggalan        z terbesar    LOF    isolation forest")
for nama, J in (("satu sensor rusak", galat), ("susunan mustahil", tukar)):
    U = np.vstack([Z, J])
    S = [
        np.abs(U).max(1),
        -LocalOutlierFactor(20).fit(U).negative_outlier_factor_,
        -IsolationForest(n_estimators=300, random_state=0).fit(U).score_samples(U),
    ]
    tepat = [(np.argsort(-s)[:n] >= len(Z)).mean() for s in S]
    print(f"{nama:<20}" + "".join(f"{t:>14.2f}" for t in tepat))
print(f"\n{n} baris buatan di antara {len(Z)} baris asli, tebakan acak {n/len(U):.2f}")
