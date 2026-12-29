"""Tokoh kunci dan kelompok pada jaringan klub karate Zachary."""

import networkx as nx

G = nx.karate_club_graph()
nx.set_edge_attributes(G, 1, "weight")
print(
    f"orang {len(G)}, tautan {G.number_of_edges()}, kepadatan "
    f"{nx.density(G):.3f}, pengelompokan rata-rata {nx.average_clustering(G):.3f}\n"
)
for n, c in {
    "derajat": nx.degree_centrality(G),
    "antara": nx.betweenness_centrality(G),
    "kedekatan": nx.closeness_centrality(G),
    "vektor eigen": nx.eigenvector_centrality(G),
}.items():
    print(
        f"{n:<13}",
        ", ".join(
            f"{i} ({v:.2f})" for i, v in sorted(c.items(), key=lambda t: -t[1])[:5]
        ),
    )
klub = [{i for i in G if G.nodes[i]["club"] == k} for k in ("Mr. Hi", "Officer")]
print(f"\nmodularitas perpecahan sebenarnya {nx.community.modularity(G, klub):.3f}")
gn = next(nx.community.girvan_newman(G))
print(
    f"Girvan-Newman, dua kelompok: ukuran {[len(k) for k in gn]}, modularitas "
    f"{nx.community.modularity(G, gn):.3f}, salah letak "
    f"{min(len(gn[0] ^ klub[0]), len(gn[0] ^ klub[1]))} orang"
)
lv = nx.community.louvain_communities(G, seed=1)
print(
    f"Louvain: ukuran {sorted(map(len, lv), reverse=True)}, modularitas "
    f"{nx.community.modularity(G, lv):.3f}"
)
