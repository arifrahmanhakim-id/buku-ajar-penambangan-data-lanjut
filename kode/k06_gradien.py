"""Gradient boosting dari awal, mengejar sisa kesalahan sedikit demi sedikit."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

x = np.array([[1.0], [2], [3], [4], [5]])
y = np.array([10.0, 12, 20, 24, 24])
f = np.full(5, y.mean())
print("tebakan awal", f[0], " MSE", f"{((y-f)**2).mean():.2f}")
for t in range(1, 4):
    sisa = y - f
    h = DecisionTreeRegressor(max_depth=1).fit(x, sisa)
    f = f + 0.5 * h.predict(x)
    print(
        f"putaran {t}: sisa {np.round(sisa, 2)}, batas x < "
        f"{h.tree_.threshold[0]}\n   tambahan {np.round(h.predict(x), 2)}\n   "
        f"tebakan {np.round(f, 2)}  MSE {((y-f)**2).mean():.2f}"
    )
