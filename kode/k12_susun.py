"""Menyusun jaringan pertemanan dari daftar hadir 14 acara, lalu mencari tokoh dan kelompoknya."""

import networkx as nx
from networkx.algorithms import bipartite

B = nx.davis_southern_women_graph()
W, A = B.graph["top"], B.graph["bottom"]
print(f"orang {len(W)}, acara {len(A)}, kehadiran {B.number_of_edges()}")
print(
    "hadir terbanyak:",
    ", ".join(
        f"{n} {k}"
        for n, k in sorted(((n, B.degree(n)) for n in W), key=lambda t: -t[1])[:4]
    ),
)
print(
    "acara teramai:  ",
    ", ".join(
        f"{n} {k}"
        for n, k in sorted(((n, B.degree(n)) for n in A), key=lambda t: -t[1])[:3]
    ),
)
G = bipartite.weighted_projected_graph(B, W)
print(
    "\ndua orang dihubungkan bila menghadiri sekian acara yang sama\nbatas  tautan  kepadatan  gugus  terpencil"
)
for m in (1, 2, 3, 4):
    H = nx.Graph()
    H.add_nodes_from(W)
    H.add_edges_from((a, b) for a, b, w in G.edges(data="weight") if w >= m)
    print(
        f"{m:>4}{H.number_of_edges():>8}{nx.density(H):>10.2f}"
        f"{nx.number_connected_components(H):>8}{nx.number_of_isolates(H):>9}"
    )
H = nx.Graph()
H.add_nodes_from(W)
H.add_weighted_edges_from((a, b, w) for a, b, w in G.edges(data="weight") if w >= 3)
b = nx.betweenness_centrality(H)
d = nx.degree_centrality(H)
print(
    "\nbatas 3 acara, sentralitas antara\n  ",
    ", ".join(
        f"{n} {v:.2f}"
        for n, v in sorted(b.items(), key=lambda t: (-t[1], t[0]))[:4]
    ),
)
K = nx.community.louvain_communities(H, weight="weight", seed=2)
for i, k in enumerate(
    sorted((k for k in K if len(k) > 1), key=len, reverse=True), 1
):
    print(f"kelompok {i}: " + ", ".join(sorted(n.split()[0] for n in k)))
print(
    "sendirian:",
    ", ".join(sorted(n for n in H if H.degree(n) == 0)),
    f"| modularitas {nx.community.modularity(H, K):.2f}",
)
