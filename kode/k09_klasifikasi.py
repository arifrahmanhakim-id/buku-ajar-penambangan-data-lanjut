"""Memakai rata-rata vektor kata untuk mengenali sentimen."""

import re
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from data_buku import UNDUHAN, nusax

W = KeyedVectors.load(str(UNDUHAN.parent / "word2vec_id.kv"))
a, b = pd.concat([nusax("train"), nusax("valid")]), nusax("test")
pecah = lambda t: re.findall(r"[a-z]+", t.lower())
k = [w for t in b.text for w in pecah(t)]
print(f"kata ulasan yang punya vektor {np.mean([w in W for w in k]):.1%}")
T = TfidfVectorizer(sublinear_tf=True).fit(a.text)
idf = dict(zip(T.get_feature_names_out(), T.idf_))
besar = max(idf.values())


def rata(teks, bobot):
    return np.array(
        [
            np.average(
                [W[w] for w in s] or [np.zeros(100)],
                axis=0,
                weights=[idf.get(w, besar) if bobot else 1 for w in s] or [1],
            )
            for s in ([w for w in pecah(t) if w in W] for t in teks)
        ]
    )


F = {"TF-IDF": (T.transform(a.text), T.transform(b.text), 10)}
for n, q in (("rata-rata vektor", 0), ("rata-rata berbobot IDF", 1)):
    s = StandardScaler().fit(rata(a.text, q))
    F[n] = (s.transform(rata(a.text, q)), s.transform(rata(b.text, q)), 0.01)
print(
    f"\nF1 makro menurut banyaknya data latih\n{'fitur':<26}"
    + "".join(f"{n:>7}" for n in (50, 150, 600))
)
urut = np.random.default_rng(0).permutation(len(a))
ya = a.label.to_numpy()
for n, (A, B, C) in F.items():
    print(
        f"{n:<26}"
        + "".join(
            f"{f1_score(b.label, LogisticRegression(C=C, max_iter=3000).fit(A[urut[:m]], ya[urut[:m]]).predict(B), average='macro'):>7.3f}"
            for m in (50, 150, 600)
        )
    )
