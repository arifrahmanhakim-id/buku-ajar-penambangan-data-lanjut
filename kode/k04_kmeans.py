"""Menjalankan k-means langkah demi langkah pada enam titik."""

import numpy as np

X = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], float)
P = X[[0, 2]].copy()
for putaran in range(1, 6):
    jarak = ((X[:, None] - P) ** 2).sum(2)
    k = jarak.argmin(1)
    J = jarak.min(1).sum()
    baru = np.array([X[k == j].mean(0) for j in range(2)])
    print(
        f"putaran {putaran}: kelompok {k + 1}, J = {J:.2f}, pusat baru",
        *[f"({a:.2f}; {b:.2f})" for a, b in baru],
    )
    if np.allclose(baru, P):
        print("pusat tidak berubah, selesai")
        break
    P = baru
