"""Menebak tautan yang disembunyikan pada jaringan pengembang GitHub."""

import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score
from data_buku import github

G = github()
G.remove_nodes_from([n for n in list(G) if G.degree(n) < 30])
G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
print(
    f"pengembang {len(G)}, tautan {G.number_of_edges()}, kepadatan "
    f"{nx.density(G):.4f}"
)
rng = np.random.default_rng(0)
E = np.array(sorted(map(sorted, G.edges())))
N = np.array(sorted(G))
pos = E[rng.choice(len(E), 3000, replace=False)]
neg = []
while len(neg) < 3000:
    a, b = rng.choice(N, 2, replace=False)
    if not G.has_edge(a, b):
        neg.append((a, b))
G.remove_edges_from(map(tuple, pos))
T = [tuple(map(int, t)) for t in np.vstack([pos, neg])]
y = np.r_[np.ones(3000), np.zeros(3000)]
K = {n: set(G[n]) for n in G}
sama = [K[a] & K[b] for a, b in T]
S = {
    "tetangga bersama": [len(s) for s in sama],
    "Jaccard": [len(s) / max(1, len(K[a] | K[b])) for s, (a, b) in zip(sama, T)],
    "Adamic-Adar": [sum(1 / np.log(len(K[z])) for z in s) for s in sama],
    "hasil kali derajat": [len(K[a]) * len(K[b]) for a, b in T],
}
print("\ncara                  ROC-AUC   tepat pada 500 teratas")
for n, s in S.items():
    print(
        f"{n:<22}{roc_auc_score(y, s):>7.3f}"
        f"{y[np.argsort(-np.array(s), kind="stable")[:500]].mean():>15.2f}"
    )
print(
    f"tautan yang hilang tanpa tetangga bersama: "
    f"{np.mean([len(s) == 0 for s in sama[:3000]]):.1%}"
)
