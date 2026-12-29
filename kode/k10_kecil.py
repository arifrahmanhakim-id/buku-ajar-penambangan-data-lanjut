"""Menghitung semua ukuran sentralitas pada jaringan tujuh orang."""

import networkx as nx

G = nx.Graph(
    [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("C", "D"),
        ("D", "E"),
        ("E", "F"),
        ("E", "G"),
        ("F", "G"),
    ]
)
print(
    f"simpul {len(G)}, tautan {G.number_of_edges()}, kepadatan "
    f"{nx.density(G):.3f}, diameter {nx.diameter(G)}, jarak rata-rata "
    f"{nx.average_shortest_path_length(G):.3f}\n"
)
b, c, e, k = (
    nx.betweenness_centrality(G, normalized=False),
    nx.closeness_centrality(G),
    nx.eigenvector_centrality_numpy(G),
    nx.clustering(G),
)
p = nx.pagerank(G)
print("simpul derajat  antara  kedekatan  vektor eigen  PageRank  pengelompokan")
for n in G:
    print(
        f"{n:>4}{G.degree(n):>8}{b[n]:>9.1f}{c[n]:>10.3f}{abs(e[n]):>13.3f}"
        f"{p[n]:>11.3f}{k[n]:>12.3f}"
    )
Q = nx.community.modularity(G, [{"A", "B", "C"}, {"D", "E", "F", "G"}])
print(
    f"\nmodularitas ABC | DEFG = {Q:.3f}, semua satu kelompok = "
    f"{nx.community.modularity(G, [set(G)]):.3f}"
)
