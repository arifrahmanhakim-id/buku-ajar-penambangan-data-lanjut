"""Menghitung TF-IDF tiga dokumen kecil dan kemiripan antardokumennya."""

import numpy as np

D = {"D1": "kopi enak kopi panas", "D2": "kopi dingin", "D3": "layanan enak ramah"}
K = sorted({k for t in D.values() for k in t.split()})
tf = np.array([[t.split().count(k) for k in K] for t in D.values()])
df = (tf > 0).sum(0)
idf = np.log(3 / df)
W = tf * idf
print("kata     " + "".join(f"{k:>9}" for k in K))
print("df       " + "".join(f"{v:>9}" for v in df))
print("idf      " + "".join(f"{v:>9.3f}" for v in idf))
for n, w in zip(D, W):
    print(f"TF-IDF {n}" + "".join(f"{v:>9.3f}" for v in w))
U = W / np.linalg.norm(W, axis=1, keepdims=True)
print(
    "\nkosinus D1-D2",
    f"{U[0]@U[1]:.3f}",
    " D1-D3",
    f"{U[0]@U[2]:.3f}",
    " D2-D3",
    f"{U[1]@U[2]:.3f}",
)
