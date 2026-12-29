"""Membandingkan pengklasifikasi sentimen pada data NusaX dan membaca kekeliruannya."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC
from data_buku import nusax

a, b = pd.concat([nusax("train"), nusax("valid")]), nusax("test")
print("latih", len(a), a.label.value_counts().to_dict())
print("uji  ", len(b), b.label.value_counts().to_dict(), "\n")
kata = lambda: TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
huruf = lambda: TfidfVectorizer(
    analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
)
POS, NEG = set(
    "bagus enak nyaman ramah murah cepat suka puas lezat senang terbaik".split()
), set(
    "buruk mahal lambat kecewa kotor rusak jelek kurang tidak mengecewakan parah".split()
)


def kamus(t):
    s = sum((k in POS) - (k in NEG) for k in t.lower().split())
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"


P = {"kamus 22 kata": b.text.map(kamus)}
for n, m in {
    "Naive Bayes, hitungan kata": make_pipeline(CountVectorizer(), MultinomialNB()),
    "regresi logistik, TF-IDF kata": make_pipeline(
        kata(), LogisticRegression(C=10, max_iter=2000)
    ),
    "SVM, TF-IDF kata": make_pipeline(kata(), LinearSVC()),
    "SVM, kata dan potongan huruf": make_pipeline(
        make_union(kata(), huruf()), LinearSVC()
    ),
}.items():
    P[n] = m.fit(a.text, a.label).predict(b.text)
print(f"{'cara':<32}{'akurasi':>8}{'F1 makro':>10}")
for n, p in P.items():
    print(
        f"{n:<32}{accuracy_score(b.label, p):>8.3f}"
        f"{f1_score(b.label, p, average='macro'):>10.3f}"
    )
L = ["negative", "neutral", "positive"]
p = P["SVM, kata dan potongan huruf"]
print(
    "\nbaris = sebenarnya, kolom = tebakan\n"
    + pd.DataFrame(confusion_matrix(b.label, p, labels=L), L, L).to_string()
)
m = make_pipeline(
    TfidfVectorizer(sublinear_tf=True), LogisticRegression(C=10, max_iter=2000)
).fit(a.text, a.label)
v = m[0].get_feature_names_out()
print()
for c, w in zip(m[1].classes_, m[1].coef_):
    print(f"{c:<9}", ", ".join(v[np.argsort(-w)[:8]]))
s = b.assign(p=p)
s = s[(s.label != s.p) & (s.text.str.len() < 85)]
print("\ncontoh kekeliruan")
for r in s.head(4).itertuples():
    print(f"  [{r.label} -> {r.p}] {r.text}")
