"""Mengukur goyahnya hasil pengujian dan manfaat pembagian berstrata."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER]
rng = np.random.default_rng(0)
pilih = rng.choice(len(y), 400, replace=False)
Xk, yk = X.iloc[pilih], y[pilih]
print(
    f"contoh kecil 400 mahasiswa, putus kuliah {yk.mean():.1%}, data uji 80 "
    f"orang, 200 kali undian\n"
)
for nama, s in (("acak biasa", None), ("berstrata", yk)):
    P, R = [], []
    for i in range(200):
        a, b, c, e = train_test_split(
            Xk, yk, test_size=80, stratify=s, random_state=i
        )
        P.append(e.mean())
        R.append(
            recall_score(
                e,
                make_pipeline(StandardScaler(), LogisticRegression())
                .fit(a, c)
                .predict(b),
            )
        )
    print(
        f"{nama:<11} bagian putus kuliah di data uji {min(P):.1%} sampai "
        f"{max(P):.1%}\n"
        f"{'':<11} recall {np.mean(R):.2f} (simpangan {np.std(R):.3f})"
    )
