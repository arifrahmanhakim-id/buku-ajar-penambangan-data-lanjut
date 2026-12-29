"""Validasi silang bersarang mencegah nilai pemenang yang terlalu bagus."""

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import SVC

G = {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.01, 0.1, 1]}
biasa, sarang = [], []
for i in range(20):
    rng = np.random.default_rng(i)
    X = rng.normal(size=(80, 10))
    y = rng.permutation(np.repeat([0, 1], 40))
    cari = GridSearchCV(
        SVC(), G, cv=StratifiedKFold(5, shuffle=True, random_state=i)
    )
    biasa.append(cari.fit(X, y).best_score_)
    sarang.append(
        cross_val_score(
            cari, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=100 + i)
        ).mean()
    )
print("label diundi, 16 calon parameter, 20 kali ulangan; akurasi yang jujur 0.50")
print(f"nilai pemenang GridSearchCV   {np.mean(biasa):.3f}")
print(f"validasi silang bersarang     {np.mean(sarang):.3f}")
