"""Spektrogram, pita mel, dan MFCC yang ditulis dari awal."""

import numpy as np
from scipy.fft import dct

LAJU = 16000
mel = lambda f: 2595 * np.log10(1 + f / 700)
hertz = lambda m: 700 * (10 ** (m / 2595) - 1)


def spektrogram(x, jendela=400, geser=160, n=512):
    """Kuasa setiap frekuensi (kolom) pada setiap potongan waktu (baris)."""
    awal = np.arange(0, len(x) - jendela + 1, geser)
    potong = x[awal[:, None] + np.arange(jendela)] * np.hanning(jendela)
    return np.abs(np.fft.rfft(potong, n)) ** 2 / n


def saringan(banyak=40, n=512):
    """Segitiga yang jaraknya sama pada skala mel."""
    t = hertz(np.linspace(mel(50), mel(LAJU / 2), banyak + 2))
    f = np.fft.rfftfreq(n, 1 / LAJU)
    return np.array(
        [
            np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None)
            for a, b, c in zip(t, t[1:], t[2:])
        ]
    )


def mfcc(x, banyak=20):
    return dct(np.log(spektrogram(x) @ saringan().T + 1e-6), norm="ortho")[
        :, :banyak
    ]


def ringkas(x):
    """Rata-rata dan simpangan 20 koefisien, 40 angka untuk satu rekaman."""
    c = mfcc(x)
    return np.r_[c.mean(0), c.std(0)]
