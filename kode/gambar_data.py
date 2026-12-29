"""Menghasilkan titik koordinat gambar buku dari data yang sama dengan programnya."""
import sys
from pathlib import Path
import numpy as np
T = Path(__file__).resolve().parents[1] / "buku" / "sumber" / "data"
def simpan(n, P): (T / f"{n}.txt").write_text("".join(f"({a:.3g},{b:.3g})" for a, b in P), encoding="utf-8"); print(n, len(P))
def bentuk():
    from sklearn.datasets import make_moons
    from sklearn.cluster import KMeans
    X, y = make_moons(160, noise=.06, random_state=1); k = KMeans(2, n_init=10, random_state=0).fit_predict(X)
    simpan("sabit_a", X[k == 0]); simpan("sabit_b", X[k == 1]); simpan("sabit_1", X[y == 0]); simpan("sabit_2", X[y == 1])
def udara_():
    from data_buku import udara
    from statsmodels.tsa.stattools import acf
    from statsmodels.tsa.seasonal import STL
    y = udara()["O3"].resample("D").mean().interpolate(); r = STL(y, period=365, robust=True).fit()
    m = np.arange(len(y)) / 365.25 + 2013.16; s = slice(None, None, 6)
    simpan("ozon", zip(m[s], y.rolling(7, min_periods=1).mean()[s])) if 0 else simpan("ozon", list(zip(m[s] - 2013, y.rolling(7, min_periods=1).mean().to_numpy()[s])))
    simpan("ozon_tren", list(zip(m[::20] - 2013, r.trend.to_numpy()[::20]))); simpan("ozon_musim", list(zip(m[::10] - 2013, r.seasonal.rolling(15, min_periods=1).mean().to_numpy()[::10])))
    simpan("acf", list(enumerate(acf(y, nlags=30))))
def suara_():
    from data_buku import suara
    from ciri_suara import spektrogram, saringan
    X, d = suara()
    for nama in ("rooster", "rain"):
        x = X[np.flatnonzero(d.category == nama)[0]]; g = x[: 80000 // 200 * 200].reshape(-1, 400); simpan(f"gel_{nama}", [(i * .025, v) for i, a in enumerate(g) for v in (a.min(), a.max())])
        S = np.log10(spektrogram(x) @ saringan(24).T + 1e-6)[:480].reshape(48, 10, 24).mean(1)
        (T / f"spek_{nama}.txt").write_text("\n".join(f"{i*.1:.2f} {j+1} {S[i, j]:.2f}" for j in range(24) for i in range(48)), encoding="utf-8")
def karate():
    import networkx as nx
    G = nx.karate_club_graph(); p = nx.spring_layout(G, seed=4, iterations=200); a = [n for n in G if G.nodes[n]["club"] == "Mr. Hi"]
    s = "".join(f"\\draw[abusedang,line width=.35pt] ({4*p[u][0]:.2f},{2.6*p[u][1]:.2f}) -- ({4*p[v][0]:.2f},{2.6*p[v][1]:.2f});\n" for u, v in G.edges())
    s += "".join(f"\\node[circle,inner sep=0pt,minimum size={3.6+.22*G.degree(n):.1f}mm,font=\\sffamily\\tiny,{'fill=marun,text=white' if n in a else 'fill=abumuda,draw=abu'}] at ({4*p[n][0]:.2f},{2.6*p[n][1]:.2f}) {{{n}}};\n" for n in G); (T / "karate.txt").write_text(s, encoding="utf-8")
def davis():
    import networkx as nx
    from networkx.algorithms import bipartite
    B = nx.davis_southern_women_graph(); W = B.graph["top"]; G = bipartite.weighted_projected_graph(B, W); H = nx.Graph(); H.add_nodes_from(W); H.add_weighted_edges_from((a, b, w) for a, b, w in G.edges(data="weight") if w >= 3)
    H.remove_nodes_from([n for n in W if not H.degree(n)]); K = max(nx.community.louvain_communities(H, weight="weight", seed=2), key=len); p = nx.spring_layout(H, seed=8, iterations=300)
    s = "".join(f"\\draw[abusedang,line width={.25*(d['weight']-2):.2f}mm] ({4.6*p[u][0]:.2f},{2.8*p[u][1]:.2f}) -- ({4.6*p[v][0]:.2f},{2.8*p[v][1]:.2f});\n" for u, v, d in H.edges(data=True))
    s += "".join(f"\\node[rounded corners=2pt,inner sep=1.6pt,font=\\sffamily\\scriptsize,{'fill=marun,text=white' if n in K else 'fill=abumuda,draw=abu'}] at ({4.6*p[n][0]:.2f},{2.8*p[n][1]:.2f}) {{{n.split()[0]}}};\n" for n in H); (T / "davis.txt").write_text(s, encoding="utf-8")
def kata():
    from gensim.models import KeyedVectors
    W = KeyedVectors.load(str(T.parents[2] / "data" / "word2vec_id.kv")); K = "dokter perawat pasien sungai danau laut raja ratu sultan ayam ikan sapi senin selasa rabu".split(); X = np.array([W.get_vector(k, norm=True) for k in K]); X -= X.mean(0); U, S, _ = np.linalg.svd(X); P = U[:, :2] * S[:2]; L = P.copy()
    for _ in range(300):  # label yang bertumpuk digeser ke atas dan ke bawah
        for i in range(len(K)):
            for j in range(i):
                if abs(L[i, 0] - L[j, 0]) < .17 and abs(d := L[i, 1] - L[j, 1]) < .085: g = .01 if d >= 0 else -.01; L[i, 1] += g; L[j, 1] -= g
    P = L
    (T / "peta_kata.txt").write_text("".join(f"\\node[font=\\sffamily\\scriptsize,text={'marun' if i//3 % 2 == 0 else 'abu'}] at (axis cs:{P[i,0]:.3f},{P[i,1]:.3f}) {{{k}}};\n" for i, k in enumerate(K)), encoding="utf-8"); print(np.round(P, 2).tolist())
if __name__ == "__main__":
    for a in sys.argv[1:]: globals()[a]()
