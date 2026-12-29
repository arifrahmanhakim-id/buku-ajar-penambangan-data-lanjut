"""Memeriksa kesesuaian dengan aturan layanan dan mencari kemacetan."""

import numpy as np
from k14_log import buat

L = buat()
J = L.groupby("kasus").kegiatan.agg(list)
n = len(J)
surat = J[J.map(lambda j: "Terbit surat" in j)]
aturan = {
    "surat terbit tanpa cek keuangan": surat.map(lambda j: "Cek keuangan" not in j),
    "berkas diperbaiki lebih dari sekali": J.map(
        lambda j: j.count("Perbaiki berkas") > 1
    ),
    "surat terbit tanpa persetujuan kaprodi": surat.map(
        lambda j: "Setuju kaprodi" not in j
    ),
}
print("pemeriksaan aturan")
for a, s in aturan.items():
    print(f"  {a:<40}{s.sum():>4} dari {len(s)} kasus ({s.mean():.1%})")
L["tunggu"] = L.groupby("kasus").waktu.diff().dt.total_seconds() / 3600
r = (
    L.dropna()
    .groupby("kegiatan")
    .tunggu.agg(["size", "median", "mean", "sum"])
    .sort_values("sum", ascending=False)
)
print(
    "\nwaktu dari kegiatan sebelumnya (jam)\nkegiatan          kali  median  rata-rata  bagian waktu"
)
for k, a in r.iterrows():
    print(
        f"{k:<16}{a['size']:>6.0f}{a['median']:>8.1f}{a['mean']:>10.1f}"
        f"{a['sum']/r['sum'].sum():>12.0%}"
    )
T = L.groupby("kasus").waktu.agg(
    lambda w: (w.max() - w.min()).total_seconds() / 86400
)
u = J.map(lambda j: j.count("Perbaiki berkas"))
print("\nlama kasus (hari) menurut banyaknya perbaikan")
for k in range(3):
    print(f"  {k} kali: {(u == k).sum():>3} kasus, median {T[u == k].median():.1f}")
hari = (L.waktu.max() - L.waktu.min()).total_seconds() / 86400
print(
    f"\nhukum Little: {n/hari:.2f} kasus per hari x {T.mean():.2f} hari = "
    f"{n/hari*T.mean():.1f} kasus sedang berjalan"
)
