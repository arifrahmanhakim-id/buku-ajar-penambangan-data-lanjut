"""Membersihkan ulasan berbahasa Indonesia tahap demi tahap."""

import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from data_buku import nusax

BAKU = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "yg": "yang",
    "bgt": "banget",
    "tdk": "tidak",
    "dgn": "dengan",
    "krn": "karena",
    "utk": "untuk",
}
BUANG = set(
    "yang di ke dari dan ini itu untuk dengan ada adalah juga saya kami pada".split()
)
akar = StemmerFactory().create_stemmer()
t = "Makanannya enak BGT!!! tapi pelayanannya gak ramah, saya menunggu 45 menit di http://contoh.id"
print("asli       ", t)
t = re.sub(r"http\S+", " ", t.lower())
t = re.sub(r"[^a-z\s-]", " ", t)
print("bersih     ", " ".join(t.split()))
k = t.split()
print("token      ", *k)
k = [BAKU.get(a, a) for a in k]
print("baku       ", *k)
k = [a for a in k if a not in BUANG]
print("tanpa buang", *k)
print("kata dasar ", *[akar.stem(a) for a in k])
d = nusax("train")
semua = [re.findall(r"[a-z]+", s.lower()) for s in d.text]
print(f"\ndata latih NusaX: {len(d)} teks, {sum(map(len, semua))} token")
print("kosakata asli", len({a for s in semua for a in s}), end="")
b = [[BAKU.get(a, a) for a in s] for s in semua]
print(", sesudah kata baku", len({a for s in b for a in s}), end="")
peta = {a: akar.stem(a) for s in b for a in s}
print(", sesudah kata dasar", len(set(peta.values())))
