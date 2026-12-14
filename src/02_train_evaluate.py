"""
02_train_evaluate.py  --  grouped / random cross-validation, nested hyper-parameter search.

What changed relative to v1:
  * validation is grouped by reportReference (v1 used a plain shuffled KFold over
    records, so several rows of the same paper sat in train and test at once);
  * the random-KFold result is still computed, but only as the "leakage gap"
    control it should always have been;
  * hyper-parameters are selected inside each outer fold (nested CV), not once
    on the full data;
  * three seeds per configuration, so every number is mean +- sd over folds;
  * the Robs < 98 % subset is re-run as an ablation of the v1 target truncation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

BASE = Path(__file__).resolve().parents[1]
DATA, RES = BASE / "data", BASE / "results"
RES.mkdir(exist_ok=True)

meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
GROUPS, FEATURES = meta["groups"], meta["features"]
df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")

X = df[FEATURES].to_numpy(float)
y = df["Robs"].to_numpy(float)
g = df["ref"].astype(str).to_numpy()

N_SPLITS, SEEDS = 5, [42, 7, 2024]

PARAM_GRID = {
    "max_depth": [3, 4, 6],
    "min_child_weight": [1, 5],
    "learning_rate": [0.05],
    "n_estimators": [400, 800],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
    "reg_lambda": [1.0],
}


def metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
        "medae": float(np.median(np.abs(y_true - y_pred))),
    }


def xgb(seed):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist",
                        random_state=seed, n_jobs=4, verbosity=0)


def rf(seed=42):
    return RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                 random_state=42, n_jobs=4)


def ridge(seed=42):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()),
                     ("m", Ridge(alpha=3.0))])


def run_cv(name, splitter_factory, model_factory, tune, y_vec=y, X_mat=X, g_vec=g):
    """Outer CV; hyper-parameters (if tune) are re-selected inside every fold."""
    rows, oof = [], np.full(len(y_vec), np.nan)
    for k, seed in enumerate(SEEDS):
        splitter = splitter_factory(seed)
        fold_preds = {}
        for f, (tr, te) in enumerate(splitter.split(X_mat, y_vec, g_vec)):
            if tune:
                inner = GroupKFold(n_splits=3).split(X_mat[tr], y_vec[tr], g_vec[tr])
                gs = GridSearchCV(model_factory(seed), PARAM_GRID, cv=inner,
                                  scoring="r2", n_jobs=1)
                gs.fit(X_mat[tr], y_vec[tr])
                est = gs.best_estimator_
            else:
                est = model_factory(seed)
                est.fit(X_mat[tr], y_vec[tr])
            fold_preds[f] = (te, est.predict(X_mat[te]))
        # pooled out-of-fold metrics for this seed
        idx = np.concatenate([v[0] for v in fold_preds.values()])
        pred = np.concatenate([v[1] for v in fold_preds.values()])
        m = metrics(y_vec[idx], pred)
        m.update(model=name, seed=seed, scheme=splitter_factory.__name__)
        rows.append(m)
        if k == 0:
            for f, (te, p) in fold_preds.items():
                oof[te] = p
    r = pd.DataFrame(rows)
    return {
        "model": name,
        "scheme": splitter_factory.__name__,
        "n": int(len(y_vec)),
        "r2_mean": float(r.r2.mean()), "r2_sd": float(r.r2.std(ddof=1)),
        "rmse_mean": float(r.rmse.mean()), "rmse_sd": float(r.rmse.std(ddof=1)),
        "mae_mean": float(r.mae.mean()), "mae_sd": float(r.mae.std(ddof=1)),
        "medae_mean": float(r.medae.mean()),
        "r2_seeds": r.r2.round(4).tolist(),
    }, oof


def grouped(seed):
    return GroupKFold(n_splits=N_SPLITS)


def random_(seed):
    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def dummy(seed=42):
    class _Dummy:
        def fit(self, a, b):
            self.v = float(np.median(b))
            return self

        def predict(self, a):
            return np.full(len(a), self.v)
    return _Dummy()


def main(y_vec, X_mat, g_vec, tag):
    out, oofs = [], {}
    for scheme in (grouped, random_):
        for name, factory, tune in [("XGBoost", xgb, True),
                                    ("RandomForest", rf, False),
                                    ("Ridge", ridge, False),
                                    ("Median-baseline", dummy, False)]:
            r, oof = run_cv(name, scheme, factory, tune, y_vec, X_mat, g_vec)
            r["subset"] = tag
            out.append(r)
            oofs[f"{tag}__{r['scheme']}__{name}"] = oof
            print(f"{tag:10s} {r['scheme']:14s} {name:16s} "
                  f"R2={r['r2_mean']:.4f}+-{r['r2_sd']:.4f}  "
                  f"RMSE={r['rmse_mean']:.2f}+-{r['rmse_sd']:.2f}  "
                  f"MAE={r['mae_mean']:.2f}")
    return out, oofs


res, oof_all = main(y, X, g, "full")

# ---- ablation: the v1 target truncation -------------------------------------
mask = y < 98.0
res_tr, oof_tr = main(y[mask], X[mask], g[mask], "robs<98")
res += res_tr
oof_all.update(oof_tr)

pd.DataFrame(res).to_csv(RES / "cv_results.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(RES / "oof_predictions.npz", **oof_all)

# ---- regime errors on the full-data out-of-fold predictions ------------------
best = [r for r in res if r["subset"] == "full" and r["scheme"] == "grouped"
        and r["model"] == "XGBoost"][0]
print("\nbest (grouped, XGBoost): R2 %.4f +- %.4f" % (best["r2_mean"], best["r2_sd"]))

oof = oof_all["full__grouped__XGBoost"]
regimes = [(0, 50), (50, 90), (90, 95), (95, 99), (99, 100.1)]
rows = []
for lo, hi in regimes:
    m = (y >= lo) & (y < hi)
    if m.sum() < 5:
        continue
    rows.append({"regime": f"{lo}-{hi}", "n": int(m.sum()),
                 "mae": mean_absolute_error(y[m], oof[m]),
                 "bias": float(np.mean(oof[m] - y[m])),
                 "rmse": float(np.sqrt(mean_squared_error(y[m], oof[m])))})
reg = pd.DataFrame(rows)
reg.to_csv(RES / "regime_errors.csv", index=False, encoding="utf-8-sig")
print(reg.round(2).to_string(index=False))

json.dump({"n": int(len(y)), "features": FEATURES}, open(RES / "run_info.json", "w"))
print("\nwritten -> results/cv_results.csv, oof_predictions.npz, regime_errors.csv")



