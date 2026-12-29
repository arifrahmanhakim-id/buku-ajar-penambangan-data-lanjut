# Buku Ajar Penambangan Data Lanjut

Kode, notebook, data, dan soal latihan untuk **Buku Ajar Penambangan Data Lanjut, Menemukan Pola, Membaca Makna, Mengambil Keputusan** karya Dewi Marini Umi Atmaja.

| Folder | Isi |
|---|---|
| `kode/` | Program Python bernomor menurut bab, `hasil_*.txt` memuat keluarannya |
| `notebook/` | Notebook setiap bab |
| `data/` | Data percobaan, sebagian diunduh saat program pertama kali dijalankan |
| `presentasi/` | Salindia setiap bab |
| `soal/` | Soal latihan tanpa kunci |
| `referensi/` | Daftar pustaka RIS dan IEEE |

Program diuji dengan Python 3.12 dan versi pustaka pada `requirements.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS dan Linux: source .venv/bin/activate
pip install -r requirements.txt
cd kode
python k01_jenis.py
```

Beberapa program dijalankan berurutan, yaitu `k09_latih.py` sebelum `k09_klasifikasi.py` dan `k09_cari.py`, serta `k16_ulasan.py` sebelum `k16_uji.py`. Lisensi data tercantum pada lampiran buku. Log cuti akademik pada Bab 14 adalah simulasi.
