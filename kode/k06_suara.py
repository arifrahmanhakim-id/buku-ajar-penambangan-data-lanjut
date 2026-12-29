"""Menghitung ketepatan suara terbanyak ketika pemilih bebas dan ketika saling meniru."""

import numpy as np
from math import comb

f = lambda n, p: sum(
    comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1)
)
print("pemilih   p=0.45   p=0.60   p=0.70")
for n in (1, 3, 5, 11, 25, 101):
    print(f"{n:>7}" + "".join(f"{f(n, p):>9.3f}" for p in (0.45, 0.6, 0.7)))
rng = np.random.default_rng(0)
print(
    "\n25 pemilih dengan p=0.70, sebagian menyalin satu pemimpin (200.000 simulasi)"
)
for r in (0, 0.3, 0.6, 1):
    pemimpin = rng.random((200000, 1)) < 0.7
    sendiri = rng.random((200000, 25)) < 0.7
    tiru = rng.random((200000, 25)) < r
    print(
        f"peluang menyalin {r:<4} ketepatan "
        f"{(np.where(tiru, pemimpin, sendiri).sum(1) > 12).mean():.3f}"
    )
