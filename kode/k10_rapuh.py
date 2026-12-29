"""Mengukur kekokohan jaringan ketika simpulnya hilang."""

import networkx as nx
import numpy as np
from data_buku import github

G = github()
n = len(G)
D = np.array([g for _, g in G.degree()])
print(
    f"simpul {n}, tautan {G.number_of_edges()}, derajat median "
    f"{np.median(D):.0f}, rata-rata {D.mean():.1f}, terbesar {D.max()}"
)
u = np.sort(D)[::-1]
print(f"1% pengembang teratas memegang {u[: n // 100].sum() / D.sum():.0%} ujung tautan\n")
rng = np.random.default_rng(0)
urut = {
    "acak": list(rng.permutation(list(G))),
    "derajat terbesar": sorted(G, key=lambda s: (-G.degree(s), s)),
}
acak = nx.gnm_random_graph(n, G.number_of_edges(), seed=0)
print("bagian simpul yang masih terhubung dalam komponen terbesar")
print("dihapus            " + "".join(f"{b:>8.0%}" for b in (0, 0.01, 0.05, 0.1, 0.2)))


def sisa(G, U):
    t = []
    for b in (0, 0.01, 0.05, 0.1, 0.2):
        H = G.copy()
        H.remove_nodes_from(U[: int(b * n)])
        t.append(len(max(nx.connected_components(H), key=len)) / len(H))
    return t


for nama, U in urut.items():
    print(f"{nama:<19}" + "".join(f"{s:>8.2f}" for s in sisa(G, U)))
U = sorted(acak, key=lambda s: (-acak.degree(s), s))
print(f"{'jaringan undian*':<19}" + "".join(f"{s:>8.2f}" for s in sisa(acak, U)))
print("* tautan diundi, simpul berderajat terbesar dihapus lebih dahulu")
