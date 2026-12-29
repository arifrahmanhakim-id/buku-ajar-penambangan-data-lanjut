"""Menguji empat cara mengisi nilai kosong dengan menyembunyikan nilai yang diketahui."""

import numpy as np
from sklearn.impute import KNNImputer
from data_buku import udara

d = udara().loc["2016-01":"2016-06"].copy()
asli = d["NO2"].copy()
rng = np.random.default_rng(0)
print(
    f"{'cara':<22}{'celah 1 jam':>12}{'celah 24 jam':>14}   (rata-rata galat "
    f"mutlak)"
)
hasil = {}
for panjang in (1, 24):
    tutup = np.zeros(len(d), bool)
    for a in rng.choice(len(d) - 24, 240 // panjang, replace=False):
        tutup[a : a + panjang] = True
    tutup &= asli.notna().to_numpy()
    x = asli.mask(tutup)
    lain = d.drop(columns="NO2").assign(NO2=x)[
        ["NO2", "PM2.5", "CO", "O3", "TEMP", "WSPM"]
    ]
    z = (lain - lain.mean()) / lain.std()
    knn = (
        KNNImputer(n_neighbors=10).fit_transform(z)[:, 0] * lain.NO2.std()
        + lain.NO2.mean()
    )
    for nama, isi in {
        "rata-rata": x.fillna(x.mean()),
        "nilai terakhir": x.ffill(),
        "garis lurus": x.interpolate(),
        "tetangga terdekat": knn,
    }.items():
        hasil.setdefault(nama, []).append(
            np.abs(np.asarray(isi) - asli.to_numpy())[tutup].mean()
        )
for nama, (a, b) in hasil.items():
    print(f"{nama:<22}{a:>12.1f}{b:>14.1f}")
