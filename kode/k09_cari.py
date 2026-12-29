"""Mencari teks yang serupa dengan TF-IDF dan rata-rata vektor kata."""

import re
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from data_buku import nusax

wv = KeyedVectors.load("../data/word2vec_id.kv")
d = pd.concat([nusax(b) for b in ("train", "valid", "test")], ignore_index=True)
pecah = lambda t: re.findall(r"[a-z]+", t.lower())
v = TfidfVectorizer(tokenizer=pecah, token_pattern=None, sublinear_tf=True)
T = v.fit_transform(d.text)
idf = dict(zip(v.get_feature_names_out(), v.idf_))


def rata(t):
    k = [w for w in pecah(t) if w in wv and w in idf]
    if not k:
        return np.zeros(wv.vector_size)
    return np.average([wv[w] for w in k], axis=0, weights=[idf[w] for w in k])


D = normalize([rata(t) for t in d.text])
for q in ("hidangan lezat", "kendaraan mogok di jalan"):
    print("kueri:", q)
    s1 = (T @ v.transform([q]).T).toarray().ravel()
    s2 = D @ normalize([rata(q)])[0]
    for n, s in (("TF-IDF", s1), ("vektor", s2)):
        for i in np.argsort(-s, kind="stable")[:2]:
            print(f"  {n}  {s[i]:.2f}  {d.text[i][:66]}")
y = d.label.to_numpy()
S = {"TF-IDF": (T @ T.T).toarray(), "vektor kata": D @ D.T}
S["gabungan"] = (S["TF-IDF"] + S["vektor kata"]) / 2
print("\nbagian dari lima teks terdekat yang sentimennya sama")
for n, s in S.items():
    np.fill_diagonal(s, -1)
    i = np.argsort(-s, axis=1, kind="stable")[:, :5]
    print(f"  {n:<12}{(y[i] == y[:, None]).mean():.3f}")
print(f"  {'acak':<12}{sum((y == k).mean() ** 2 for k in set(y)):.3f}")
print("\nkemiripan pasangan berlawanan pada vektor kata")
for a, b in (("baik", "buruk"), ("mahal", "murah")):
    print(f"  {a} dan {b}: {wv.similarity(a, b):.2f}")
