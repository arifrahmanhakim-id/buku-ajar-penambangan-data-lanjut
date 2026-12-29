"""Memeriksa apakah peluang yang disebut model sesuai dengan kenyataan."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
a, b, c, e = train_test_split(
    X[ANGKA + BINER], y, stratify=y, test_size=0.3, random_state=0
)
M = {
    "regresi logistik": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "naive Bayes": GaussianNB(),
    "naive Bayes + kalibrasi": CalibratedClassifierCV(
        GaussianNB(), method="isotonic", cv=5
    ),
}
P = {n: m.fit(a, c).predict_proba(b)[:, 1] for n, m in M.items()}


def galat(p, kotak=5):
    """Selisih rata-rata antara peluang dan kenyataan, ditimbang isi kotaknya."""
    k = np.minimum((p * kotak).astype(int), kotak - 1)
    return sum(
        (k == i).mean() * abs(p[k == i].mean() - e[k == i].mean())
        for i in np.unique(k)
    )


print("model                    ROC-AUC   Brier   galat kalibrasi")
for n, p in P.items():
    print(
        f"{n:<25}{roc_auc_score(e, p):>7.3f}{brier_score_loss(e, p):>8.3f}"
        f"{galat(p):>12.3f}"
    )
print("\npeluang       naive Bayes            sesudah kalibrasi")
print("yang disebut  banyak  nyatanya putus  banyak  nyatanya putus")
for i in range(5):
    t = f"{i/5:.1f} - {(i+1)/5:.1f}".ljust(12)
    for n in list(P)[1:]:
        k = np.minimum((P[n] * 5).astype(int), 4) == i
        t += f"{k.sum():>8}{e[k].mean():>12.2f}    "
    print(t.rstrip())
