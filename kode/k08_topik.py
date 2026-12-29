"""Menemukan topik ulasan tanpa label dengan faktorisasi matriks."""

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from data_buku import nusax

d = pd.concat([nusax(b) for b in ("train", "valid", "test")], ignore_index=True)
buang = """yang dan di ke dari ini itu untuk dengan ada tidak saya juga sudah
akan bisa pada adalah karena kami karna nya sangat banyak lebih saja tapi kalau
atau jadi seperti dalam para oleh sebagai anda aku kamu dia mereka kita lagi
satu telah masih hanya hari tak agar secara bagi menjadi sama sekali""".split()
v = TfidfVectorizer(
    min_df=5, max_df=0.3, stop_words=buang, token_pattern=r"[a-z]{3,}"
)
A = v.fit_transform(d.text.str.lower())
m = NMF(6, init="nndsvda", random_state=0, max_iter=600).fit(A)
W = m.transform(A)
nama = np.array(v.get_feature_names_out())
t = W.argmax(1)
print(f"{A.shape[0]} teks, {A.shape[1]} kata\n")
for i, h in enumerate(m.components_):
    k = t == i
    neg = (d.label[k] == "negative").mean()
    print(
        f"topik {i+1} ({k.sum():>3} teks, negatif {neg:.2f}): "
        f"{', '.join(nama[h.argsort()[::-1][:6]])}"
    )
i = W[:, 0].argmax()
print("\nteks paling khas topik 1:", d.text[i][:62])
