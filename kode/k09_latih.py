"""Melatih Word2Vec dan FastText pada Wikipedia bahasa Indonesia, lalu memeriksa hasilnya."""

import numpy as np
from gensim.models import FastText, Word2Vec
from data_buku import UNDUHAN, wikipedia

S = wikipedia()
print(f"kalimat {len(S):,}, token {sum(map(len, S)):,}")
P = dict(
    vector_size=100,
    window=5,
    min_count=10,
    negative=10,
    sg=1,
    seed=1,
    workers=1,
    epochs=3,
)
W = Word2Vec(S, **P).wv
F = FastText(S, bucket=100000, **{**P, "epochs": 1}).wv
W.save(str(UNDUHAN.parent / "word2vec_id.kv"))
print("kosakata", len(W), "\n\ntetangga terdekat menurut Word2Vec")
for k in ("dokter", "sungai", "raja", "sepak", "murah"):
    print(
        f"  {k:<8}", ", ".join(f"{a} {s:.2f}" for a, s in W.most_similar(k, topn=5))
    )
print("\nanalogi")
A = [
    ("indonesia", "jakarta", "jepang", "tokyo"),
    ("indonesia", "jakarta", "prancis", "paris"),
    ("pria", "raja", "wanita", "ratu"),
    ("ayah", "ibu", "kakek", "nenek"),
]
for a, b, c, d in A:
    h = [x for x, _ in W.most_similar(positive=[b, c], negative=[a], topn=10)]
    print(
        f"  {a} : {b} = {c} : {h[0]:<12} harapan {d}, peringkat "
        f"{h.index(d)+1 if d in h else 'lebih dari 10'}"
    )
print("\nkata yang tidak ada di kosakata")
for k in ("dokternyalah", "menyungaikan"):
    print(
        f"  {k:<14} ada di Word2Vec: {'ya' if k in W else 'tidak':<6} "
        f"FastText: {', '.join(a for a, _ in F.most_similar(k, topn=4))}"
    )
