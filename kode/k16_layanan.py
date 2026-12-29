"""Purwarupa layanan web yang menilai satu ulasan. Jalankan: uvicorn k16_layanan:app"""

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Pemilah Ulasan")
model = joblib.load("../data/pemilah_ulasan.joblib")


class Ulasan(BaseModel):
    teks: str = Field(min_length=3, max_length=2000)


@app.post("/nilai")
def nilai(u: Ulasan):
    p = float(model.predict_proba([u.teks])[0, 1])
    return {"peluang_keluhan": round(p, 3), "perlu_dibaca_dulu": p >= 0.4}
