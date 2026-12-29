"""Mencari kapan penambahan pohon perlu dihentikan."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER]
a, u, c, w = train_test_split(X, y, stratify=y, test_size=0.25, random_state=0)
a, v, c, e = train_test_split(a, c, stratify=c, test_size=0.25, random_state=0)
print(f"latih {len(c)}, validasi {len(e)}, uji {len(w)}\n")
print("laju    pohon terbaik   validasi     uji   uji pada pohon ke-1000")
J = {}
for laju in (0.3, 0.1, 0.03):
    m = GradientBoostingClassifier(
        n_estimators=1000, learning_rate=laju, subsample=0.7, random_state=0
    ).fit(a, c)
    L, V, U = (
        np.array([log_loss(t, p) for p in m.staged_predict_proba(Q)])
        for Q, t in ((a, c), (v, e), (u, w))
    )
    k = V.argmin()
    J[laju] = L, V
    print(f"{laju:<8}{k+1:>10}{V[k]:>13.3f}{U[k]:>9.3f}{U[-1]:>14.3f}")
L, V = J[0.1]
print("\nlaju 0,1        " + "".join(f"{n:>8}" for n in (10, 50, 100, 300, 1000)))
for n, s in (("rugi latih", L), ("rugi validasi", V)):
    print(f"{n:<16}" + "".join(f"{s[i-1]:>8.3f}" for i in (10, 50, 100, 300, 1000)))
print("\nrandom forest   pohon   akurasi OOB   akurasi uji")
for n in (25, 100, 400):
    m = RandomForestClassifier(n, oob_score=True, random_state=0).fit(a, c)
    print(f"{n:>21}{m.oob_score_:>12.3f}{m.score(u, w):>14.3f}")
