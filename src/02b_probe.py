"""
02b_probe.py  --  exploratory: why is grouped R2 ~ 0, and does the choice of target matter?

Three questions:
  Q1  How much of the variance of Robs is BETWEEN studies rather than within them?
      (If most of it is between-study, no pooled model can generalise to a new study.)
  Q2  Does the same pipeline predict an intrinsic membrane property (A, B) better
      than it predicts rejection?  If yes, the problem is the target, not the method.
  Q3  Within a single study, do the recorded operating variables explain anything?
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parents[1]
DATA, RES = BASE / "data", BASE / "results"
meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
FEATURES, GROUPS = meta["features"], meta["groups"]
df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")

X = df[FEATURES].to_numpy(float)
g = df["ref"].astype(str).to_numpy()


def cv(Xm, yv, gv, scheme, model="rf"):
    mk = (lambda: RandomForestRegressor(400, min_samples_leaf=2, random_state=0, n_jobs=4)) \
        if model == "rf" else (lambda: XGBRegressor(n_estimators=500, max_depth=4,
                                                    learning_rate=0.05, subsample=0.8,
                                                    colsample_bytree=0.8, random_state=0,
                                                    n_jobs=4, tree_method="hist"))
    sp = (GroupKFold(5) if scheme == "grouped" else KFold(5, shuffle=True, random_state=0))
    pred = np.full(len(yv), np.nan)
    for tr, te in sp.split(Xm, yv, gv):
        m = mk().fit(Xm[tr], yv[tr])
        pred[te] = m.predict(Xm[te])
    return r2_score(yv, pred), float(np.sqrt(np.mean((yv - pred) ** 2)))


print("=== Q1: variance decomposition of Robs by study ===")
y = df.Robs.to_numpy(float)
gm = df.groupby("ref").Robs.transform("mean").to_numpy(float)
ss_tot = ((y - y.mean()) ** 2).sum()
ss_between = ((gm - y.mean()) ** 2).sum()
print(f"between-study share of total SS : {ss_between/ss_tot:.3f}")
print(f"within-study  share of total SS : {1-ss_between/ss_tot:.3f}")
print(f"overall sd {y.std(ddof=1):.2f}; mean within-study sd "
      f"{df.groupby('ref').Robs.std().mean():.2f}")

print("\n=== Q2: same features, different target ===")
targets = {"Robs": df.Robs.to_numpy(float),
           "log10 A": np.log10(df.A.clip(lower=1e-4).to_numpy(float)),
           "log10 B": np.log10(df.B.clip(lower=1e-6).to_numpy(float))}
rows = []
for tname, yv in targets.items():
    for scheme in ("grouped", "random"):
        for mdl in ("rf", "xgb"):
            r2, rmse = cv(X, yv, g, scheme, mdl)
            rows.append({"target": tname, "scheme": scheme, "model": mdl,
                         "r2": round(r2, 4), "rmse": round(rmse, 4)})
            print(f"{tname:10s} {scheme:8s} {mdl:4s}  R2={r2:7.4f}  RMSE={rmse:8.4f}")
pd.DataFrame(rows).to_csv(RES / "target_probe.csv", index=False, encoding="utf-8-sig")

print("\n=== Q3: within-study variation (study-mean-centred target) ===")
yc = (y - gm)
for scheme in ("grouped", "random"):
    r2, rmse = cv(X, yc, g, scheme, "rf")
    print(f"centred Robs  {scheme:8s} R2={r2:7.4f} RMSE={rmse:.3f}")

print("\n=== Q4: single-feature baselines (grouped CV, RF) ===")
for f in ["hydraulicP", "NaCl_M", "CP"]:
    j = FEATURES.index(f)
    ok = ~np.isnan(X[:, j])
    r2, rmse = cv(X[ok][:, [j]], y[ok], g[ok], "grouped", "rf")
    print(f"{f:12s} R2={r2:7.4f}  (n={ok.sum()})")
