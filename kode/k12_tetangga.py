"""Menebak bidang pengembang GitHub dari bidang tetangganya."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data_buku import UNDUHAN, github

G = github()
f = pd.read_csv(UNDUHAN / "github" / "musae_git_target.csv").set_index("id")
y = f.ml_target
N = np.array(sorted(G))
Y = y.loc[N].to_numpy()
E = np.array(list(G.edges()))
beda = (y.loc[E[:, 0]].to_numpy() != y.loc[E[:, 1]].to_numpy()).mean()
p = Y.mean()
print(f"pengembang pembelajaran mesin {p:.1%}, sisanya pengembang web")
print(f"tautan antarbidang {beda:.3f}, bila acak {2 * p * (1 - p):.3f}\n")
rng = np.random.default_rng(0)
print("label diketahui   tetangga langsung   dirambatkan 10 putaran")
posisi = {s: i for i, s in enumerate(N)}
a = np.array([posisi[s] for s in E[:, 0]])
b = np.array([posisi[s] for s in E[:, 1]])
for bagian in (0.01, 0.1, 0.5):
    tahu = rng.random(len(N)) < bagian
    s = np.where(tahu, Y, Y[tahu].mean()).astype(float)
    awal, hasil = s.copy(), []
    for putar in range(10):
        jumlah = np.bincount(a, s[b], len(N)) + np.bincount(b, s[a], len(N))
        s = jumlah / (np.bincount(a, minlength=len(N)) + np.bincount(b, minlength=len(N)))
        s[tahu] = awal[tahu]
        hasil.append(roc_auc_score(Y[~tahu], s[~tahu]))
    print(f"{bagian:>10.0%}{hasil[0]:>20.3f}{hasil[-1]:>22.3f}")
