"""Membandingkan tebakan mayoritas, satu aturan, dan regresi logistik pada data putus kuliah."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
print(f"mahasiswa {len(y)}, putus kuliah {y.sum()} ({y.mean():.1%})")
Xl, Xu, yl, yu = train_test_split(
    X[ANGKA + BINER], y, test_size=0.25, stratify=y, random_state=0
)
print(f"data latih {len(yl)}, data uji {len(yu)}\n")

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
    Xl, yl
)
tebakan = {
    "selalu menjawab tidak": 0 * yu,
    "aturan: biaya belum lunas": (Xu.ukt_lunas == 0).astype(int),
    "aturan: tidak ada yang lulus": (Xu.mk_lulus == 0).astype(int),
    "regresi logistik": model.predict(Xu),
}
print(f"{'cara':<32}{'akurasi':>8}{'presisi':>9}{'recall':>8}{'F1':>7}")
for nama, p in tebakan.items():
    print(
        f"{nama:<32}{accuracy_score(yu, p):>8.3f}"
        f"{precision_score(yu, p, zero_division=0):>9.3f}"
        f"{recall_score(yu, p):>8.3f}{f1_score(yu, p):>7.3f}"
    )
