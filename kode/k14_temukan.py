"""Matriks jejak algoritma Alpha dan ukuran ketergantungan Heuristics Miner."""

from collections import Counter
from k14_log import buat


def ikut(J):
    return Counter((a, b) for j in J for a, b in zip(j, j[1:]))


def jejak(D, K):
    return {
        (a, b): (
            "->"
            if D[a, b] and not D[b, a]
            else "<-" if D[b, a] and not D[a, b] else "||" if D[a, b] else "#"
        )
        for a in K
        for b in K
    }


kecil = ["ABCD", "ACBD", "AED"]
D = ikut(kecil)
M = jejak(D, "ABCDE")
print("log kecil ABCD, ACBD, AED\n    " + "   ".join("ABCDE"))
for a in "ABCDE":
    print(a, " ".join(f"{M[a, b]:>3}" for b in "ABCDE"))
L = buat()
D = ikut(L.groupby("kasus").kegiatan.agg(tuple))
g = lambda a, b: (D[a, b] - D[b, a]) / (D[a, b] + D[b, a] + 1)
print("\nlog cuti akademik          a>b   b>a  ketergantungan")
for (a, b), n in sorted(D.items(), key=lambda t: -t[1]):
    print(f"{a+' > '+b:<34}"[:34] + f"{n:>5}{D[b, a]:>6}{g(a, b):>10.2f}")
