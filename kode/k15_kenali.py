"""Mengenali sepuluh jenis suara dengan MFCC dan menguji pengaruh derau."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from ciri_suara import hertz, mel, mfcc, ringkas
from data_buku import suara

print(
    "skala mel:",
    ", ".join(f"{f} Hz = {mel(f):.0f} mel" for f in (500, 1000, 4000, 8000)),
)
X, d = suara()
y, lipat = d.category.to_numpy(), d.fold.to_numpy()
print(
    "satu rekaman:",
    X.shape[1],
    "cuplikan menjadi MFCC",
    mfcc(X[0]).shape,
    "lalu",
    len(ringkas(X[0])),
    "angka\n",
)
F = np.array([ringkas(x) for x in X])
M = {
    "tetangga terdekat": lambda: KNeighborsClassifier(5),
    "random forest": lambda: RandomForestClassifier(300, random_state=0),
    "SVM RBF": lambda: SVC(C=10),
}


def nilai(buat, U=F):
    p = np.empty(len(y), object)
    for k in range(1, 6):
        p[lipat == k] = (
            make_pipeline(StandardScaler(), buat())
            .fit(F[lipat != k], y[lipat != k])
            .predict(U[lipat == k])
        )
    return p


P = {n: nilai(b) for n, b in M.items()}
for n, p in P.items():
    print(f"{n:<20} akurasi {(p == y).mean():.3f}")
p = P["SVM RBF"]
r = pd.Series(p == y).groupby(y).mean().sort_values()
print("\npaling sulit:", ", ".join(f"{k} {v:.2f}" for k, v in r.head(3).items()))
print("paling mudah:", ", ".join(f"{k} {v:.2f}" for k, v in r.tail(3).items()))
s = pd.Series(list(zip(y[p != y], p[p != y]))).value_counts()
print(
    "tertukar\n  ",
    "\n   ".join(f"{a} dikira {b} {n}x" for (a, b), n in s.head(3).items()),
)
rng = np.random.default_rng(0)
print("\nderau ditambahkan hanya pada data uji (SVM RBF)")
for snr in (30, 20, 10, 0):
    U = np.array(
        [
            ringkas(
                x
                + rng.normal(size=len(x))
                * np.sqrt((x**2).mean() / 10 ** (snr / 10))
            )
            for x in X
        ]
    )
    print(f"  SNR {snr:>2} dB  akurasi {(nilai(M['SVM RBF'], U) == y).mean():.3f}")
