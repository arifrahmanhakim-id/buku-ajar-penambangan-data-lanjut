"""Pemulusan eksponensial dan ukuran galat pada delapan angka."""

import numpy as np

y = np.array([20, 22, 21, 25, 24, 28, 27, 30.0])
print("alfa  ramalan untuk minggu 2 sampai 9                          MAE    MASE")
naif = np.abs(np.diff(y)).mean()
for a in (0.2, 0.5, 0.8):
    s = [y[0]]
    for v in y[1:]:
        s.append(a * v + (1 - a) * s[-1])
    e = np.abs(y[1:] - s[:-1]).mean()
    print(f"{a:<5}" + " ".join(f"{v:6.2f}" for v in s) + f"{e:>8.2f}{e/naif:>8.2f}")
print(f"cara naif (nilai terakhir) MAE {naif:.2f}, MASE 1.00")
