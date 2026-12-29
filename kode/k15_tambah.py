"""Menambah rekaman latih berderau agar pengenal suara lebih tahan."""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from ciri_suara import ringkas
from data_buku import suara

X, d = suara()
y, lipat = d.category.to_numpy(), d.fold.to_numpy()
rng = np.random.default_rng(0)


def derau(x, snr):
    kuat = np.sqrt((x**2).mean() / 10 ** (snr / 10))
    return x + rng.normal(size=len(x)) * kuat


F = {"bersih": np.array([ringkas(x) for x in X])}
for s in (20, 10, 0):
    F[s] = np.array([ringkas(derau(x, s)) for x in X])
acak = np.array([ringkas(derau(x, rng.uniform(0, 30))) for x in X])
geser = np.array(
    [ringkas(np.roll(x, rng.integers(len(x))) * rng.uniform(0.3, 1)) for x in X]
)
R = {
    "asli": [F["bersih"]],
    "asli + geser dan keras": [F["bersih"], geser],
    "asli + derau acak": [F["bersih"], acak],
}
print(f"{'data latih':<25}{'bersih':>8}{'20 dB':>8}{'10 dB':>8}{'0 dB':>8}")
for n, T in R.items():
    benar = {u: [] for u in F}
    for k in range(1, 6):
        a, b = lipat != k, lipat == k
        m = make_pipeline(StandardScaler(), SVC(C=10))
        m.fit(np.vstack([t[a] for t in T]), np.tile(y[a], len(T)))
        for u in F:
            benar[u].append(m.score(F[u][b], y[b]))
    print(f"{n:<25}" + "".join(f"{np.mean(v):>8.3f}" for v in benar.values()))
