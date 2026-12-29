"""Membuat log simulasi layanan cuti akademik dan menghitung jalurnya."""

from collections import Counter
import numpy as np
import pandas as pd


def buat(n=500):
    """Log simulasi. Jam tunggu mengikuti sebaran eksponensial, dan jalurnya diundi."""
    rng = np.random.default_rng(5)
    B = []
    jam = {
        "Ajukan": 0,
        "Periksa berkas": 20,
        "Perbaiki berkas": 40,
        "Cek keuangan": 12,
        "Setuju wali": 30,
        "Setuju kaprodi": 60,
        "Tolak": 10,
        "Terbit surat": 8,
    }
    for i in range(n):
        J = ["Ajukan", "Periksa berkas"]
        while rng.random() < 0.28:
            J += ["Perbaiki berkas", "Periksa berkas"]
        tengah = ["Cek keuangan", "Setuju wali"]
        J += tengah if rng.random() < 0.6 else tengah[::-1]
        if rng.random() < 0.05:
            J.remove("Cek keuangan")  # penyimpangan yang sengaja ditanam
        J += (
            ["Setuju kaprodi", "Terbit surat"] if rng.random() < 0.88 else ["Tolak"]
        )
        t = pd.Timestamp("2026-02-02 08:00") + pd.Timedelta(
            hours=float(rng.uniform(0, 1400))
        )
        for k in J:
            t += pd.Timedelta(hours=float(rng.exponential(jam[k])) if jam[k] else 0)
            B.append((f"C{i+1:03d}", k, t))
    return (
        pd.DataFrame(B, columns=["kasus", "kegiatan", "waktu"])
        .sort_values(["kasus", "waktu"], kind="stable")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    L = buat()
    L.assign(waktu=L.waktu.dt.floor("min")).to_csv(
        "../data/log_cuti.csv", index=False
    )
    print(
        L.head(6)
        .assign(waktu=L.waktu.dt.strftime("%d-%m %H:%M"))
        .to_string(index=False)
    )
    J = L.groupby("kasus").kegiatan.agg(tuple)
    V = Counter(J)
    print(
        f"\nkasus {len(J)}, kejadian {len(L)}, kegiatan "
        f"{L.kegiatan.nunique()}, jalur berbeda {len(V)}"
    )
    S = {
        "Ajukan": "A",
        "Periksa berkas": "P",
        "Perbaiki berkas": "B",
        "Cek keuangan": "K",
        "Setuju wali": "W",
        "Setuju kaprodi": "S",
        "Tolak": "T",
        "Terbit surat": "Z",
    }
    s = [f"{v} {k}" for k, v in S.items()]
    print("singkatan", ", ".join(s[:4]), "\n         ", ", ".join(s[4:]))
    c = 0
    for j, n in V.most_common(6):
        c += n
        print(f"  {' '.join(S[k] for k in j):<18}{n:>5}   kumulatif {c/len(J):.0%}")
