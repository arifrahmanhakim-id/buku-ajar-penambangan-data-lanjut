"""Membandingkan tiga cara penskalaan ketika ada satu pencilan."""

import numpy as np

x = np.array([2.0, 4, 4, 5, 6, 7, 70])
q1, q2, q3 = np.percentile(x, [25, 50, 75])
cara = {
    "asli": x,
    "min-maks": (x - x.min()) / (x.max() - x.min()),
    "z-score": (x - x.mean()) / x.std(),
    "robust": (x - q2) / (q3 - q1),
}
print(
    f"rata-rata {x.mean():.2f}, simpangan {x.std():.2f}, median {q2:.1f}, "
    f"kuartil {q1:.1f} dan {q3:.1f}\n"
)
for n, v in cara.items():
    print(f"{n:<10}" + "".join(f"{a:>8.2f}" for a in v))
