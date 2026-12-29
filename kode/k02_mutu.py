"""Memeriksa kelengkapan dan pencilan pada data kualitas udara."""

import numpy as np
import pandas as pd
from data_buku import udara

d = udara()
print(f"{len(d)} jam, {d.index[0]:%Y-%m-%d} sampai {d.index[-1]:%Y-%m-%d}\n")
print("kolom   kosong  persen   celah terpanjang (jam)")
for k in ["PM2.5", "SO2", "NO2", "CO", "O3", "TEMP"]:
    n = d[k].isna()
    celah = n.groupby((~n).cumsum()).sum().max()
    print(f"{k:<7}{n.sum():>7}{n.mean():>8.1%}{celah:>10}")

x = d["PM2.5"].dropna()
q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
iqr = q3 - q1
atas_iqr = q3 + 1.5 * iqr
atas_z = x.mean() + 3 * x.std()
print(
    f"\nPM2.5: kuartil {q1:.0f}, {q2:.0f}, {q3:.0f}; IQR {iqr:.0f}; rata-rata "
    f"{x.mean():.1f}; simpangan {x.std():.1f}"
)
print(
    f"batas IQR {atas_iqr:.1f} menandai {(x > atas_iqr).sum()} jam ("
    f"{(x > atas_iqr).mean():.1%})"
)
print(
    f"batas 3 simpangan {atas_z:.1f} menandai {(x > atas_z).sum()} jam ("
    f"{(x > atas_z).mean():.1%})"
)
musim = (x > atas_iqr).groupby(x.index.month).mean()
print(
    "bagian jam yang ditandai IQR pada Januari",
    f"{musim[1]:.1%}",
    "dan Agustus",
    f"{musim[8]:.1%}",
)
