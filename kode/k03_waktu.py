"""Membandingkan lipatan acak dan lipatan berurutan pada data kualitas udara."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
from data_buku import udara

d = (
    udara()
    .loc["2015-03":"2017-02", ["PM2.5", "TEMP", "PRES", "DEWP", "WSPM"]]
    .dropna()
)
X = d.drop(columns="PM2.5").assign(urutan=np.arange(len(d)), jam=d.index.hour)
y = d["PM2.5"]
akhir = d.index >= "2016-09"
m = RandomForestRegressor(60, min_samples_leaf=3, random_state=0)


def galat(cv):
    return -cross_val_score(
        m, X[~akhir], y[~akhir], cv=cv, scoring="neg_mean_absolute_error"
    ).mean()


nyata = np.abs(m.fit(X[~akhir], y[~akhir]).predict(X[akhir]) - y[akhir]).mean()
print(
    f"dilatih sampai Agustus 2016 ({(~akhir).sum()} jam), dipakai September "
    f"2016 - Februari 2017 ({akhir.sum()} jam)\n"
)
print(
    f"lipatan acak         galat mutlak "
    f"{galat(KFold(5, shuffle=True, random_state=0)):.1f}"
)
print(f"lipatan berurutan    galat mutlak {galat(TimeSeriesSplit(5)):.1f}")
print(f"kenyataan            galat mutlak {nyata:.1f}")
print("\nlipatan berurutan pada 12 bulan:")
for i, (a, b) in enumerate(TimeSeriesSplit(5).split(np.arange(12)), 1):
    print(
        f"  {i}  latih bulan 1-{a[-1]+1}, uji bulan {b[0]+1}"
        + (f"-{b[-1]+1}" if len(b) > 1 else "")
    )
