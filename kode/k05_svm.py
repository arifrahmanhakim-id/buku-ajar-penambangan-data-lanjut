"""Garis pemisah SVM pada enam titik, lalu pengaruh kernel dan C pada data putus kuliah."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from data_buku import ANGKA, BINER, putus_kuliah

A = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5]])
b = np.array([-1, -1, -1, 1, 1, 1])
m = SVC(kernel="linear", C=1e6).fit(A, b)
w = m.coef_[0]
print(
    f"w = ({w[0]:.3f}; {w[1]:.3f}), b = {m.intercept_[0]:.3f}, lebar jalur "
    f"2/|w| = {2/np.linalg.norm(w):.3f}"
)
print(
    "vektor pendukung:",
    ", ".join(f"({p[0]:.0f}; {p[1]:.0f})" for p in m.support_vectors_),
)
print("nilai f(x):", np.round(m.decision_function(A), 2))
X, y = putus_kuliah()
X = X[ANGKA + BINER]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
print("\nkernel        C     F1")
for k in ("linear", "rbf"):
    for C in (0.1, 1, 10):
        m = make_pipeline(StandardScaler(), SVC(kernel=k, C=C))
        s = cross_val_score(m, X, y, cv=cv, scoring="f1")
        print(f"{k:<9}{C:>6}{s.mean():>7.3f}")
