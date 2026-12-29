"""Membuat vektor kata dari hitungan tetangga pada korpus kecil."""

import numpy as np

S = [
    "kucing minum susu",
    "anjing minum susu",
    "kucing makan ikan",
    "anjing makan ikan",
    "budi minum kopi",
    "budi makan nasi",
]
K = sorted({k for s in S for k in s.split()})
i = {k: n for n, k in enumerate(K)}
C = np.zeros((len(K),) * 2, int)
for s in S:
    k = s.split()
    for a in range(len(k)):
        for b in range(len(k)):
            if a != b and abs(a - b) <= 2:
                C[i[k[a]], i[k[b]]] += 1
print("hitungan tetangga dalam jarak dua kata")
T = ["kucing", "anjing", "kopi", "nasi"]
kol = ["minum", "makan", "susu", "ikan", "budi"]
print(" " * 8 + "".join(f"{k:>7}" for k in kol))
for t in T:
    print(f"{t:<8}" + "".join(f"{C[i[t], i[k]]:>7}" for k in kol))
N = C.sum()
P = np.maximum(np.log2(np.maximum(C * N / np.outer(C.sum(1), C.sum(0)), 1e-9)), 0)
print(
    f"\njumlah hitungan {N}; PPMI kucing-susu {P[i['kucing'], i['susu']]:.3f}; "
    f"PPMI kucing-minum {P[i['kucing'], i['minum']]:.3f}"
)
cos = (
    lambda M, a, b: M[i[a]]
    @ M[i[b]]
    / np.linalg.norm(M[i[a]])
    / np.linalg.norm(M[i[b]])
)
print("kosinus      hitungan   PPMI")
for a, b in (("kucing", "anjing"), ("kucing", "nasi"), ("susu", "ikan")):
    print(f"{a}-{b:<8}{cos(C, a, b):>8.3f}{cos(P, a, b):>8.3f}")
