"""Menghitung entropi, Gini, dan perolehan informasi, lalu melihat pohon yang terlalu dalam."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from data_buku import ANGKA, BINER, putus_kuliah

H = lambda a, b: -sum(p * np.log2(p) for p in (a / (a + b), b / (a + b)) if p)
G = lambda a, b: 1 - (a / (a + b)) ** 2 - (b / (a + b)) ** 2
print(f"simpul awal (5 putus, 9 lanjut): entropi {H(5, 9):.3f}, Gini {G(5, 9):.3f}")
for nama, c in {
    "biaya lunas": [(2, 7), (3, 2)],
    "perantau": [(3, 4), (2, 5)],
}.items():
    print(
        f"  dibelah menurut {nama:<12} perolehan informasi "
        f"{H(5, 9) - sum((a + b) / 14 * H(a, b) for a, b in c):.3f}, "
        f"penurunan Gini {G(5, 9) - sum((a + b) / 14 * G(a, b) for a, b in c):.3f}"
    )
X, y = putus_kuliah()
X = X[ANGKA + BINER]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("\nkedalaman   F1 latih   F1 uji   daun")
for k in (2, 3, 5, 8, 12, None):
    s = cross_validate(
        DecisionTreeClassifier(max_depth=k, random_state=0),
        X,
        y,
        cv=cv,
        scoring="f1",
        return_train_score=True,
        return_estimator=True,
    )
    print(
        f"{str(k or 'bebas'):>9}{s['train_score'].mean():>11.3f}"
        f"{s['test_score'].mean():>9.3f}"
        f"{np.mean([m.get_n_leaves() for m in s['estimator']]):>7.0f}"
    )
print("\npohon sedalam dua tingkat")
print(
    export_text(
        DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y),
        feature_names=list(X.columns),
    )
)
