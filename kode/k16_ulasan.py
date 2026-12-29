"""Contoh tugas besar: memilah ulasan pelanggan dan menghitung manfaatnya."""

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline, make_union
from data_buku import nusax


def model(C=10):
    return make_pipeline(
        make_union(
            TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2)),
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True
            ),
        ),
        LogisticRegression(C=C, max_iter=3000),
    )


def data(b):
    d = nusax(b)
    return d.text, (d.label == "negative").astype(int).to_numpy()


if __name__ == "__main__":
    a, b = data("train"), data("valid")
    X, y = pd.concat([a[0], b[0]]), np.r_[a[1], b[1]]
    Xu, yu = data("test")
    print(
        f"latih {len(y)} teks, keluhan {y.mean():.0%}; uji {len(yu)} teks, "
        f"keluhan {yu.mean():.0%}\n\n   C   PR-AUC validasi silang"
    )
    N = {
        C: cross_val_score(model(C), X, y, cv=5, scoring="average_precision").mean()
        for C in (1, 10, 100)
    }
    for C, v in N.items():
        print(f"{C:>4}{v:>12.3f}")
    m = model(max(N, key=N.get)).fit(X, y)
    p = m.predict_proba(Xu)[:, 1]
    urut = np.argsort(-p, kind="stable")
    print("\nulasan dibaca   keluhan ditemukan   bila urutan acak")
    for n in (50, 100, 150, 200):
        print(
            f"{n:>9}{yu[urut[:n]].sum():>15} ("
            f"{yu[urut[:n]].sum()/yu.sum():.0%}){yu.sum()*n/len(yu):>16.0f}"
        )
    q = np.searchsorted(np.cumsum(yu[urut]), 0.9 * yu.sum()) + 1
    print(
        f"untuk menemukan 90% keluhan cukup dibaca {q} dari {len(yu)} "
        f"ulasan\ndengan 20 detik per ulasan hemat {(0.9*len(yu)-q)*20/60:.0f} "
        f"menit"
    )
    joblib.dump(m, "../data/pemilah_ulasan.joblib")
