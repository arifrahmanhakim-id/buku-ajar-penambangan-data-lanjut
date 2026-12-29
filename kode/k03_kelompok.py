"""Akibat memisahkan baris milik orang yang sama ke data latih dan data uji (data simulasi)."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

rng = np.random.default_rng(0)
orang = np.repeat(np.arange(60), 10)  # 60 orang, masing-masing 10 rekaman
ciri = rng.normal(size=(60, 8))[orang]  # ciri khas setiap orang
X = ciri + 0.3 * rng.normal(size=(600, 8))
y = rng.integers(0, 2, 60)[orang]  # label diundi per orang
m = RandomForestClassifier(200, random_state=0)
print("label diundi, jadi akurasi yang jujur sekitar 0.50")
acak = KFold(5, shuffle=True, random_state=0)
print(f"lipatan acak        {cross_val_score(m, X, y, cv=acak).mean():.2f}")
s = cross_val_score(m, X, y, cv=GroupKFold(5), groups=orang)
print(f"lipatan per orang   {s.mean():.2f}")
