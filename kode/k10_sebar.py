"""Mensimulasikan penyebaran kabar dari tiga pemilihan penyebar awal."""

import networkx as nx
import numpy as np

G = nx.karate_club_graph()
rng = np.random.default_rng(0)


def sebar(awal, p):
    tahu, baru = set(awal), list(awal)
    while baru:
        baru = [
            t
            for s in baru
            for t in G[s]
            if t not in tahu and rng.random() < p and not tahu.add(t)
        ]
    return len(tahu)


d = sorted(G, key=lambda n: -G.degree(n))
pilihan = {
    "dua derajat terbesar": d[:2],
    "0 dan 2, bertetangga": [0, 2],
    "dua derajat terkecil": d[-2:],
}
print(
    "rata-rata orang yang tahu dari 34, 3.000 simulasi\npenyebar awal              p=0.05  p=0.10  p=0.20"
)
for n, a in pilihan.items():
    print(
        f"{n:<21}{str(a):<9}"
        + "".join(
            f"{np.mean([sebar(a, p) for _ in range(3000)]):>5.1f}   "
            for p in (0.05, 0.1, 0.2)
        )
    )
