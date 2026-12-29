"""Menghitung nilai perseorangan dari nilai kelompok dan penilaian antaranggota."""

import numpy as np

N = ["Ani", "Budi", "Citra", "Dodi"]
S = np.array([[0, 4, 5, 2], [5, 0, 5, 3], [4, 4, 0, 2], [5, 4, 5, 0.0]])
kelompok = 84
rata = S.sum(0) / 3
faktor = np.clip(rata / rata.mean(), 0.8, 1.1)
print("anggota  rata-rata diterima  faktor  nilai akhir")
for n, r, f in zip(N, rata, faktor):
    print(f"{n:<8}{r:>12.2f}{f:>13.2f}{min(100, kelompok * f):>11.1f}")
R = {
    "masalah dan data": (20, 85),
    "metode": (25, 80),
    "evaluasi": (25, 78),
    "purwarupa": (15, 90),
    "presentasi": (15, 88),
}
print(f"\nnilai rubrik kelompok {sum(b * s for b, s in R.values()) / 100:.2f}")
