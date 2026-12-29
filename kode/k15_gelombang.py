"""Pencuplikan, nada semu, dan transformasi Fourier pada nada buatan."""

import numpy as np


def puncak(f, laju, n=None):
    n = n or laju
    t = np.arange(n) / laju
    return np.argmax(np.abs(np.fft.rfft(np.sin(2 * np.pi * f * t)))) * laju / n


print("nada asli   laju 8000   laju 16000")
for f in (440, 3000, 5000, 7000):
    print(f"{f:>6} Hz{puncak(f, 8000):>10.0f}{puncak(f, 16000):>12.0f}")
x = np.array([0, 1, 0, -1.0])
print("\nDFT dari [0, 1, 0, -1]:", np.round(np.fft.fft(x), 3))
laju = 16000
t = np.arange(laju) / laju
y = 1.0 * np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 1200 * t)
A = np.abs(np.fft.rfft(y)) * 2 / laju
print(
    "campuran dua nada, puncaknya",
    ", ".join(f"{i} Hz besar {A[i]:.2f}" for i in np.argsort(-A)[:2]),
)
print("\njendela   ketelitian nada   ketelitian waktu")
for n in (256, 512, 2048):
    print(f"{n:>5}{laju/n:>13.1f} Hz{1000*n/laju:>14.1f} ms")
