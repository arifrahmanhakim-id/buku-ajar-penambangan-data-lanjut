"""Naive Bayes dengan pemulusan Laplace pada empat ulasan."""

from collections import Counter
from math import log, exp

latih = [
    ("bagus cepat bagus", "positif"),
    ("cepat ramah", "positif"),
    ("lambat rusak", "negatif"),
    ("rusak bagus", "negatif"),
]
uji = "bagus rusak cepat"
V = {k for t, _ in latih for k in t.split()}
skor = {}
for c in ("positif", "negatif"):
    n = Counter(k for t, l in latih if l == c for k in t.split())
    total = sum(n.values())
    s = log(sum(l == c for _, l in latih) / len(latih))
    print(
        f"{c}: {total} kata,",
        ", ".join(f"P({k}) = {n[k]+1}/{total+len(V)}" for k in uji.split()),
    )
    skor[c] = s + sum(log((n[k] + 1) / (total + len(V))) for k in uji.split())
z = sum(map(exp, skor.values()))
for c, s in skor.items():
    print(f"skor log {c} {s:.3f}, peluang {exp(s)/z:.3f}")
