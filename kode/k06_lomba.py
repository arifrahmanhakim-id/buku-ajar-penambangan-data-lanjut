"""Membandingkan pohon tunggal, bagging, boosting, voting, dan stacking pada lipatan yang sama."""

import time
import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from data_buku import ANGKA, BINER, putus_kuliah

X, y = putus_kuliah()
X = X[ANGKA + BINER]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
LR = make_pipeline(StandardScaler(), LogisticRegression())
SV = make_pipeline(StandardScaler(), SVC(C=1))
RF = RandomForestClassifier(300, min_samples_leaf=3, random_state=0)
XG = XGBClassifier(
    n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
    random_state=0, n_jobs=1
)
T = [("lr", LR), ("rf", RF), ("xg", XG)]
M = {
    "regresi logistik": LR,
    "SVM RBF": SV,
    "pohon sedalam 5": DecisionTreeClassifier(max_depth=5, random_state=0),
    "bagging 100 pohon": BaggingClassifier(
        DecisionTreeClassifier(), 100, random_state=0
    ),
    "random forest": RF,
    "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=0),
    "XGBoost": XG,
    "voting peluang": VotingClassifier(T, voting="soft"),
    "stacking": StackingClassifier(T, LogisticRegression(), cv=3),
}
print(f"{'model':<20}{'F1':>7}{'simpangan':>11}{'ROC-AUC':>9}")
S = {}
for n, m in M.items():
    s = cross_validate(m, X, y, cv=cv, scoring=("f1", "roc_auc"))
    S[n] = s["test_f1"]
    print(
        f"{n:<20}{s['test_f1'].mean():>7.3f}{s['test_f1'].std(ddof=1):>11.3f}"
        f"{s['test_roc_auc'].mean():>9.3f}"
    )
b = S["voting peluang"] - S["regresi logistik"]
print(
    "\nvoting dikurangi regresi logistik per lipatan\n  ",
    " ".join(f"{v:+.3f}" for v in b),
    f"  rata-rata {b.mean():+.3f}",
)
r = RF.fit(X, y).feature_importances_
print(
    "fitur terpenting random forest\n  ",
    ", ".join(f"{X.columns[i]} {r[i]:.2f}" for i in np.argsort(-r)[:5]),
)
