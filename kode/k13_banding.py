"""Uji mundur enam peramal ozon harian untuk tujuh hari ke depan."""

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from data_buku import udara

y = udara()["O3"].resample("D").mean().interpolate()
H = 7
awal = range(len(y) - 364, len(y) - H + 1, 14)


def fitur(h):
    """Fitur yang sudah diketahui h hari sebelum tanggal ramalan."""
    t = 2 * np.pi * y.index.dayofyear / 365.25
    g = y.shift(h)
    return pd.DataFrame(
        {
            "lalu": g,
            "rata7": g.rolling(7).mean(),
            "rata30": g.rolling(30).mean(),
            "sin": np.sin(t),
            "cos": np.cos(t),
        },
        index=y.index,
    )


X = {h: fitur(h) for h in range(1, H + 1)}


def pohon(t):
    return [
        HistGradientBoostingRegressor(
            max_iter=80, learning_rate=0.06, max_leaf_nodes=8, random_state=0
        )
        .fit(X[h].iloc[30 + h : t], y.iloc[30 + h : t])
        .predict(X[h].iloc[[t + h - 1]])[0]
        for h in range(1, H + 1)
    ]


def fourier(n):
    t = 2 * np.pi * n.dayofyear / 365.25
    return np.column_stack([np.sin(t), np.cos(t)])


P = {
    "nilai terakhir": lambda t: np.repeat(y.iloc[t - 1], H),
    "tahun lalu": lambda t: y.iloc[t - 365 : t - 365 + H].to_numpy(),
    "rata-rata 7 hari": lambda t: np.repeat(y.iloc[t - 7 : t].mean(), H),
    "pemulusan eksponensial": lambda t: SimpleExpSmoothing(
        y.iloc[:t], initialization_method="estimated"
    )
    .fit()
    .forecast(H)
    .to_numpy(),
    "ARIMA(1,0,1) + musim": lambda t: ARIMA(
        y.iloc[:t], order=(1, 0, 1), exog=fourier(y.index[:t])
    )
    .fit()
    .forecast(H, exog=fourier(y.index[t : t + H]))
    .to_numpy(),
    "gradient boosting": pohon,
}
naif = np.abs(np.diff(y.iloc[: awal[0]])).mean()
print(
    f"{len(awal)} titik awal, 7 hari per ramalan, pembagi MASE {naif:.2f}\n\n"
    f"{'peramal':<25}{'MAE':>6}{'MASE':>7}{'hari 1':>9}{'hari 7':>8}"
)
for n, f in P.items():
    E = np.array([np.abs(f(t) - y.iloc[t : t + H].to_numpy()) for t in awal])
    print(
        f"{n:<25}{E.mean():>6.1f}{E.mean()/naif:>7.2f}{E[:, 0].mean():>9.1f}"
        f"{E[:, 6].mean():>8.1f}"
    )
