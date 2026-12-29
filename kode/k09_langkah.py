"""Satu langkah belajar skip-gram dengan dua kata pengecoh."""

import numpy as np

s = lambda z: 1 / (1 + np.exp(-z))
v = np.array([0.5, 0.2])
U = {
    "minum": (np.array([0.4, 0.1]), 1),
    "meja": (np.array([0.3, -0.2]), 0),
    "langit": (np.array([-0.1, 0.6]), 0),
}
g = np.zeros(2)
rugi = 0
baru = {}
for k, (u, t) in U.items():
    p = s(v @ u)
    rugi -= np.log(p if t else 1 - p)
    g += (p - t) * u
    baru[k] = u - 0.5 * (p - t) * v
    print(
        f"{k:<8} sasaran {t}, u.v = {v@u:.3f}, peluang {p:.3f}, vektor baru "
        f"{np.round(baru[k], 3)}"
    )
v2 = v - 0.5 * g
r2 = -sum(
    np.log(s(v2 @ baru[k]) if t else 1 - s(v2 @ baru[k])) for k, (_, t) in U.items()
)
print(f"gradien v {np.round(g, 3)}, vektor kucing baru {np.round(v2, 3)}")
print(f"kerugian {rugi:.3f} menjadi {r2:.3f}")
