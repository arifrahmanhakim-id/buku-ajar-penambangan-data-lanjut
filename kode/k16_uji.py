"""Menguji layanan pemilah ulasan sebelum didemonstrasikan."""

from fastapi.testclient import TestClient
from k16_layanan import app

c = TestClient(app)
for t in (
    "Makanannya hambar dan pelayannya kasar, saya kecewa.",
    "Tempatnya nyaman dan kopinya enak sekali.",
    "ok",
):
    r = c.post("/nilai", json={"teks": t})
    print(
        r.status_code,
        t,
        "\n   ",
        r.json() if r.status_code == 200 else "ditolak, teks terlalu pendek",
    )
a, b = (c.post("/nilai", json={"teks": "Barang rusak."}).json() for _ in range(2))
assert a == b
print("jawaban sama bila diulang: ya")
