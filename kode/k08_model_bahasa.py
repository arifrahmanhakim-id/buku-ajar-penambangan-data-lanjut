"""Vektor kalimat dari model bahasa terlatih sebagai fitur pengenal sentimen."""

import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer
from data_buku import nusax

NAMA = "intfloat/multilingual-e5-small"
tok, model = (
    AutoTokenizer.from_pretrained(NAMA),
    AutoModel.from_pretrained(NAMA).eval(),
)


def vektor(teks):
    H = []
    for i in range(0, len(teks), 32):
        t = tok(
            ["query: " + s for s in teks[i : i + 32]],
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            h = model(**t).last_hidden_state
        m = t["attention_mask"][..., None]
        H.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1))
    return torch.cat(H).numpy()


a, b = pd.concat([nusax("train"), nusax("valid")]), nusax("test")
A, B = vektor(a.text.tolist()), vektor(b.text.tolist())
p = LogisticRegression(C=30, max_iter=3000).fit(A, a.label).predict(B)
print("ukuran vektor", A.shape[1])
print(
    f"akurasi {accuracy_score(b.label, p):.3f}, F1 makro "
    f"{f1_score(b.label, p, average='macro'):.3f}"
)
s = vektor(
    [
        "Pelayanannya sangat ramah.",
        "Stafnya baik hati dan membantu.",
        "Harga makanannya terlalu mahal.",
    ]
)
print(f"kosinus kalimat 1-2 {s[0]@s[1]:.3f}, kalimat 1-3 {s[0]@s[2]:.3f}")
