"""
02c_probe_targets.py -- is a target predictable from MEMBRANE DESCRIPTORS alone?

CP is defined as exp(Jw/kf) with kf assumed 100 L m-2 h-1, and Jw = A (dP - dpi).
So A = kf ln(CP) / (dP - dpi) is an algebraical identity: if CP is in the feature
set, predicting A is arithmetic, not physics.  This probe therefore re-tests every
target with the operating / polarisation block REMOVED, so only the membrane
descriptors (chemistry, structure, modification) and recording metadata remain.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parents[1]
DATA, RES = BASE / "data", BASE / "results"
meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
GROUPS, FEATURES = meta["groups"], meta["features"]
df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")
g = df["ref"].astype(str).to_numpy()

DESC = [f for c in ("chemistry", "structure", "modification") for f in GROUPS[c]]
REC = list(GROUPS["recording"])
OPER = list(GROUPS["operation"]) + list(GROUPS["polarization"])

TARGETS = {
    "Robs": df["Robs"].to_numpy(float),
    "log10A": np.log10(df["A"].clip(lower=1e-4).to_numpy(float)),
    "log10B": np.log10(df["B"].clip(lower=1e-6).to_numpy(float)),
    "log10Jw_proxy": np.log10((df["A"].clip(lower=1e-4) *
                               (df["hydraulicP"] - 0.0).clip(lower=1.0)).to_numpy(float)),
}
FEATSETS = {"descriptors+recording": DESC + REC, "all": FEATURES,
            "recording_only": REC}

PARAMS = dict(objective="reg:squarederror", tree_method="hist", n_jobs=4, verbosity=0,
              max_depth=4, min_child_weight=5, learning_rate=0.05,
              n_estimators=400, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)


def oof_r2(X, y, groups, grouped, seeds=(42, 7, 2024)):
    scores = []
    for s in seeds:
        pred = np.full(len(y), np.nan)
        if grouped:
            splitter = GroupKFold(n_splits=5).split(X, y, groups)
        else:
            splitter = KFold(n_splits=5, shuffle=True, random_state=s).split(X, y)
        for tr, te in splitter:
            m = xgb.XGBRegressor(**PARAMS, random_state=s).fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        ok = ~np.isnan(pred)
        ss = ((y[ok] - pred[ok]) ** 2).sum()
        st = ((y[ok] - y[ok].mean()) ** 2).sum()
        scores.append(1 - ss / st)
    return float(np.mean(scores)), float(np.std(scores))


rows = []
for tname, y in TARGETS.items():
    for fname, cols in FEATSETS.items():
        X = df[cols].to_numpy(float)
        for grouped in (True, False):
            m, s = oof_r2(X, y, g, grouped)
            rows.append(dict(target=tname, features=fname, n_features=len(cols),
                             validation="GroupKFold" if grouped else "KFold",
                             r2=m, r2_sd=s))
            print(f"{tname:14s} {fname:22s} {'grouped' if grouped else 'random ':8s} "
                  f"R2={m:+.3f} (sd {s:.3f})  nfeat={len(cols)}")

pd.DataFrame(rows).to_csv(RES / "target_probe2.csv", index=False)

# how much of the variance in each target is between studies?
var = {}
for tname, y in TARGETS.items():
    ok = np.isfinite(y)
    yv, gv = y[ok], g[ok]
    grand = yv.mean()
    ss_tot = ((yv - grand) ** 2).sum()
    ss_between = sum(len(yv[gv == r]) * (yv[gv == r].mean() - grand) ** 2
                     for r in np.unique(gv))
    within_sd = np.mean([yv[gv == r].std(ddof=0) for r in np.unique(gv)
                         if (gv == r).sum() > 1])
    var[tname] = dict(between_share=float(ss_between / ss_tot),
                      overall_sd=float(yv.std(ddof=0)), mean_within_sd=float(within_sd))
    print(f"{tname:14s} between-study share={ss_between/ss_tot:.3f} "
          f"overall_sd={yv.std(ddof=0):.3f} mean_within_sd={within_sd:.3f}")
json.dump(var, open(RES / "variance_decomp.json", "w", encoding="utf-8"), indent=2)
