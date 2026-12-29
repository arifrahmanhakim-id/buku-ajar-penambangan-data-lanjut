"""Tiga putaran AdaBoost pada sepuluh titik dengan pohon satu pertanyaan."""

import numpy as np

x = np.arange(10)
y = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])
w = np.full(10, 0.1)
F = np.zeros(10)
for t in range(1, 4):
    calon = [
        (w[(h := s * np.where(x < c, 1, -1)) != y].sum(), c, s, h)
        for c in np.arange(0.5, 9.5)
        for s in (1, -1)
    ]
    e, c, s, h = min(calon, key=lambda a: round(a[0], 9))
    a = 0.5 * np.log((1 - e) / e)
    w = w * np.exp(-a * y * h)
    w /= w.sum()
    F += a * h
    print(
        f"putaran {t}: x < {c} dijawab {'+1' if s > 0 else '-1'}, galat "
        f"{e:.3f}, bobot suara {a:.3f}, salah di x = {x[h != y].tolist()}"
    )
    print("   bobot titik", " ".join(f"{v:.3f}" for v in w))
    print("   gabungan salah pada", int((np.sign(F) != y).sum()), "titik")
