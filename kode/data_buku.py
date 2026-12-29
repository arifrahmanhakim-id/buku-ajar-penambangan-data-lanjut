"""Pemuat semua data buku ajar. Berkas yang belum ada diunduh dari sumber aslinya."""

import io, re, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

UNDUHAN = Path(__file__).resolve().parents[1] / "data" / "unduhan"
UCI = "https://archive.ics.uci.edu/static/public/"


def ambil_zip(alamat, folder):
    folder.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(alamat).read())).extractall(
        folder
    )


def mahasiswa():
    """4.424 mahasiswa sebuah politeknik di Portugal (UCI 697, CC BY 4.0)."""
    f = UNDUHAN / "mahasiswa"
    if not (f / "data.csv").exists():
        ambil_zip(UCI + "697/predict+students+dropout+and+academic+success.zip", f)
    d = pd.read_csv(f / "data.csv", sep=";", encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    return d.rename(
        columns={
            "Age at enrollment": "usia",
            "Admission grade": "nilai_masuk",
            "Gender": "laki_laki",
            "Tuition fees up to date": "ukt_lunas",
            "Debtor": "berutang",
            "Scholarship holder": "beasiswa",
            "Displaced": "perantau",
            "International": "asing",
            "Course": "prodi",
            "Application mode": "jalur_masuk",
            "Daytime/evening attendance": "kelas_siang",
            "Previous qualification (grade)": "nilai_sekolah",
            "Curricular units 1st sem (enrolled)": "mk_ambil",
            "Curricular units 1st sem (approved)": "mk_lulus",
            "Curricular units 1st sem (evaluations)": "ujian",
            "Curricular units 1st sem (grade)": "nilai_sem1",
            "Curricular units 1st sem (without evaluations)": "mk_tanpa_ujian",
        }
    )


ANGKA = [
    "usia",
    "nilai_masuk",
    "nilai_sekolah",
    "mk_ambil",
    "mk_lulus",
    "ujian",
    "nilai_sem1",
    "mk_tanpa_ujian",
]
BINER = [
    "laki_laki",
    "ukt_lunas",
    "berutang",
    "beasiswa",
    "perantau",
    "asing",
    "kelas_siang",
]
KATEGORI = ["prodi", "jalur_masuk"]


def putus_kuliah():
    """Fitur yang sudah diketahui pada akhir semester 1 dan sasaran 1 = putus kuliah."""
    d = mahasiswa()
    return (
        d[ANGKA + BINER + KATEGORI],
        (d.Target == "Dropout").astype(int).to_numpy(),
    )


def udara():
    """Kualitas udara per jam di stasiun Aotizhongxin, Beijing, 2013-2017 (UCI 501, CC BY 4.0)."""
    f = UNDUHAN / "udara"
    b = list(f.glob("**/*Aotizhongxin*.csv"))
    if not b:
        ambil_zip(UCI + "501/beijing+multi+site+air+quality+data.zip", f)
        for z in f.glob("*.zip"):
            zipfile.ZipFile(z).extractall(f)
        b = list(f.glob("**/*Aotizhongxin*.csv"))
    d = pd.read_csv(b[0])
    d.index = pd.to_datetime(d[["year", "month", "day", "hour"]])
    return d[
        [
            "PM2.5",
            "PM10",
            "SO2",
            "NO2",
            "CO",
            "O3",
            "TEMP",
            "PRES",
            "DEWP",
            "RAIN",
            "WSPM",
        ]
    ]


def nusax(bagian):
    """Ulasan dan kabar berbahasa Indonesia dari NusaX (CC BY-SA 4.0). bagian: train, valid, test."""
    b = UNDUHAN / "nusax" / f"{bagian}.csv"
    if not b.exists():
        b.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/"
            f"indonesian/{bagian}.csv",
            b,
        )
    return pd.read_csv(b)


def wikipedia(n=12000):
    """Kalimat dari n artikel Wikipedia bahasa Indonesia (CC BY-SA 4.0), sudah dipecah menjadi kata."""
    import pyarrow.parquet as pq

    b = UNDUHAN / "wiki" / "id0.parquet"
    if not b.exists():
        b.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
            "20231101.id/train-00000-of-00003.parquet",
            b,
        )
    teks = [
        t
        for t in pq.read_table(b, columns=["text"])["text"].to_pylist()
        if len(t) >= 1500
    ]
    pilih = np.random.default_rng(1).choice(len(teks), n, replace=False)
    kalimat = (
        re.findall(r"[a-z]+(?:-[a-z]+)*", k)
        for i in pilih
        for k in re.split(r"[.!?\n]+", teks[i].lower())
    )
    return [k for k in kalimat if len(k) > 4]


def github():
    """Jaringan saling mengikuti 37.700 pengembang GitHub (UCI 588, CC BY 4.0)."""
    import networkx as nx

    f = UNDUHAN / "github"
    if not (f / "musae_git_edges.csv").exists():
        f.mkdir(parents=True, exist_ok=True)
        z = zipfile.ZipFile(
            io.BytesIO(urllib.request.urlopen(UCI + "588/github+musae.zip").read())
        )
        for i in z.infolist():
            if not i.is_dir():
                (f / Path(i.filename).name).write_bytes(z.read(i))
    e = pd.read_csv(f / "musae_git_edges.csv")
    e = e[e.id_1 != e.id_2]
    return nx.Graph(e.to_numpy().tolist())


def suara():
    """400 rekaman ESC-10 (CC BY) pada 16 kHz beserta tabel keterangannya."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    f = UNDUHAN / "esc"
    d = pd.read_csv(f / "esc10.csv")
    X = []
    for nama in d.filename:
        b = f / "esc10" / nama
        if not b.exists():
            b.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
                + nama,
                b,
            )
        X.append(resample_poly(wavfile.read(b)[1] / 32768, 160, 441)[:80000])
    return np.array(X, np.float32), d
