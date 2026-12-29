"""Membuat selang ramalan ozon dan memeriksa cakupannya."""

import numpy as np
from data_buku import udara

y = udara()["O3"].resample("D").mean().interpolate()
ramal = y.rolling(7).mean().shift(1)
galat = (y - ramal).dropna()
uji = galat.index[-365:]
q = lambda e, a: np.quantile(e, a, method="higher")
lama = galat[: -365]
tetap = q(lama.abs(), 0.9)
print(f"galat mutlak kuantil 90% dari {len(lama)} hari: {tetap:.1f}\n")
R = {"lebar tetap": [], "60 hari terakhir": []}
for t in uji:
    i = galat.index.get_loc(t)
    R["lebar tetap"].append(tetap)
    R["60 hari terakhir"].append(q(galat.iloc[i - 60 : i].abs(), 0.9))
musim = np.where(uji.month.isin([5, 6, 7, 8]), "Mei-Agustus", "bulan lain")
print("selang              cakupan   setengah lebar   Mei-Agustus   bulan lain")
for n, w in R.items():
    w = np.array(w)
    masuk = (galat[uji].abs() <= w).to_numpy()
    print(
        f"{n:<18}{masuk.mean():>8.1%}{w.mean():>13.1f}"
        f"{masuk[musim == 'Mei-Agustus'].mean():>17.1%}"
        f"{masuk[musim != 'Mei-Agustus'].mean():>13.1%}"
    )
w = np.array(R["60 hari terakhir"])
print("\ncontoh empat hari")
for i in (150, 151, 152, 153):
    t = uji[i]
    a, b = max(0, ramal[t] - w[i]), ramal[t] + w[i]
    print(
        f"  {t:%d-%m-%Y}  ramalan {ramal[t]:>5.1f}  selang {a:>5.1f} sampai "
        f"{b:>5.1f}  nyatanya {y[t]:>5.1f}"
    )
