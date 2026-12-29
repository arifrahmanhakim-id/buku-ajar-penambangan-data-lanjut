"""Mengelompokkan mahasiswa menurut hasil semester pertama dan menguji kestabilannya."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from data_buku import mahasiswa

d = mahasiswa()
d = d[d.mk_ambil > 0].copy()
d["bagian_lulus"] = (d.mk_lulus / d.mk_ambil).clip(0, 1)
d["ujian_per_mk"] = (d.ujian / d.mk_ambil).clip(0, 4)
K = ["usia", "nilai_masuk", "bagian_lulus", "ujian_per_mk"]
Z = StandardScaler().fit_transform(d[K].assign(usia=np.log(d.usia)))
rng = np.random.default_rng(0)
print(f"mahasiswa {len(d)}\n\n k   siluet   kestabilan")
for k in range(2, 7):
    m = KMeans(k, n_init=10, random_state=0).fit(Z)
    stabil = []
    for i in range(10):
        b = rng.choice(len(Z), len(Z))
        stabil.append(
            adjusted_rand_score(
                m.labels_, KMeans(k, n_init=5, random_state=i).fit(Z[b]).predict(Z)
            )
        )
    print(f"{k:>2}{silhouette_score(Z, m.labels_):>9.3f}{np.mean(stabil):>11.2f}")
m = KMeans(4, n_init=10, random_state=0).fit(Z)
d["klaster"] = m.labels_
r = d.groupby("klaster").agg(
    banyak=("usia", "size"),
    **{x: (x, "mean") for x in K},
    putus=("Target", lambda t: (t == "Dropout").mean()),
)
r = r.sort_values("putus").reset_index(drop=True)
r.index = list("ABCD")
print("\nprofil empat klaster (putus kuliah tidak dipakai saat mengelompokkan)")
print(r.round(2).to_string())
