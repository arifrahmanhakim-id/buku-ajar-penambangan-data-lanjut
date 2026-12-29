"""Mengubah ulasan menjadi tabel agar data tidak terstruktur dapat dihitung."""

import re
from collections import Counter
import pandas as pd

ulasan = {
    "U1": "Pengiriman cepat, barang bagus. Bagus sekali!",
    "U2": "Barang rusak, pengiriman lambat.",
    "U3": "Pelayanan bagus dan cepat.",
}
kata = {k: Counter(re.findall(r"[a-z]+", t.lower())) for k, t in ulasan.items()}
tabel = pd.DataFrame(kata).T.fillna(0).astype(int)
print(
    tabel[["bagus", "barang", "cepat", "lambat", "pengiriman", "rusak"]].to_string()
)
print(
    "\nukuran tabel lengkap:", tabel.shape[0], "baris dan", tabel.shape[1], "kolom"
)
print("sel yang bernilai nol:", f"{(tabel == 0).to_numpy().mean():.0%}")
