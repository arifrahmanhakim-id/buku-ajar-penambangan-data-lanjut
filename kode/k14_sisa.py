"""Memperkirakan sisa waktu penyelesaian kasus pada log simulasi."""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from k14_log import buat

L = buat(1500)
L["selesai"] = L.groupby("kasus").waktu.transform("max")
L["mulai"] = L.groupby("kasus").waktu.transform("min")
jam = lambda s: s.dt.total_seconds() / 3600
L["sisa"] = jam(L.selesai - L.waktu)
L["berjalan"] = jam(L.waktu - L.mulai)
L["langkah"] = L.groupby("kasus").cumcount()
for k in sorted(L.kegiatan.unique()):
    L[k] = (L.kegiatan == k).groupby(L.kasus).cumsum()
batas = L.groupby("kasus").mulai.first().quantile(0.7)
latih = L[(L.mulai < batas) & (L.selesai < batas)]
uji = L[(L.mulai >= batas) & (L.sisa > 0)]
latih = latih[latih.sisa > 0]
print(f"latih {latih.kasus.nunique()} kasus, uji {uji.kasus.nunique()} kasus\n")
F = ["berjalan", "langkah"] + sorted(L.kegiatan.unique())
m = GradientBoostingRegressor(
    loss="absolute_error", max_depth=3, n_estimators=150, random_state=0
).fit(latih[F], latih.sisa)
total = latih[latih.langkah == 0].sisa.median()
P = {
    "median total dikurangi berjalan": (total - uji.berjalan).clip(0),
    "median menurut kegiatan terakhir": uji.kegiatan.map(
        latih.groupby("kegiatan").sisa.median()
    ),
    "gradient boosting": m.predict(uji[F]),
}
print("cara                               MAE (jam)")
for n, p in P.items():
    print(f"{n:<35}{np.abs(uji.sisa - p).mean():>7.1f}")
r = latih.groupby("kegiatan").sisa.agg(["median", "size"]).sort_values("median")
print("\nsisa waktu median sesudah setiap kegiatan (jam)")
print("\n".join(f"  {k:<18}{b['median']:>6.0f}" for k, b in r[::-1].iterrows()))
