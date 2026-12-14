"""
03_explain.py  --  exact TreeSHAP, group attribution with uncertainty, ablations.

Two targets are explained:
  Robs     salt rejection, a protocol-dependent measurement
  log10 A  water permeability, an intrinsic membrane property

Outputs (results/): shap_Robs.npz, shap_logA.npz, design_map.npz, explain.json

Notes
  * SHAP values come from XGBoost's own `pred_contribs=True`, i.e. exact TreeSHAP
    (identical to shap.TreeExplainer for tree ensembles), so no extra dependency
    can move the numbers.
  * Records are not independent: 1075 rows come from 187 studies.  Bootstrap
    resampling is therefore done at study level, and that interval is reported.
  * Shares = sum of mean|SHAP| over a feature group / sum over all features.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, GroupKFold

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA, RES = BASE / "data", BASE / "results"

meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
GROUPS, FEATURES = meta["groups"], meta["features"]
df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")

X = df[FEATURES].to_numpy(float)
gref = df["ref"].astype(str).to_numpy()
TARGETS = {"Robs": df["Robs"].to_numpy(float),
           "logA": np.log10(df["A"].clip(lower=1e-4).to_numpy(float))}

PARAM_GRID = {"max_depth": [3, 4, 6], "min_child_weight": [1, 5],
              "learning_rate": [0.05], "n_estimators": [400, 800],
              "subsample": [0.8], "colsample_bytree": [0.8], "reg_lambda": [1.0]}
FIXED = dict(objective="reg:squarederror", tree_method="hist", n_jobs=4, verbosity=0)
RNG = np.random.default_rng(2024)


def dmat(A, feats=FEATURES):
    return xgb.DMatrix(A, feature_names=feats, missing=np.nan)


def fit_best(Xm, yv, gv):
    gs = GridSearchCV(xgb.XGBRegressor(**FIXED, random_state=42), PARAM_GRID,
                      cv=GroupKFold(n_splits=5).split(Xm, yv, gv),
                      scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(Xm, yv)
    return gs.best_estimator_, gs.best_params_


def shap_of(model, Xm, feats=FEATURES):
    return model.get_booster().predict(dmat(Xm, feats), pred_contribs=True)[:, :-1]


def shares_of(shap, feats=FEATURES, groups=GROUPS):
    mi = np.abs(shap).mean(axis=0)
    tot = mi.sum()
    return {k: float(sum(mi[feats.index(f)] for f in v) / tot) for k, v in groups.items()}, mi


def ci_of(shap, feats=FEATURES, groups=GROUPS, nboot=1000):
    abs_s = np.abs(shap)
    idx = {k: [feats.index(f) for f in v] for k, v in groups.items()}
    studies, sidx = np.unique(gref[:len(shap)], return_inverse=True)
    srows = [np.where(sidx == i)[0] for i in range(len(studies))]
    rec = {k: [] for k in groups}
    stu = {k: [] for k in groups}
    for _ in range(nboot):
        rows = RNG.integers(0, len(abs_s), len(abs_s))
        mi = abs_s[rows].mean(0)
        t = mi.sum()
        for k, ii in idx.items():
            rec[k].append(mi[ii].sum() / t)
        pick = RNG.integers(0, len(studies), len(studies))
        mi = abs_s[np.concatenate([srows[i] for i in pick])].mean(0)
        t = mi.sum()
        for k, ii in idx.items():
            stu[k].append(mi[ii].sum() / t)
    return {k: {"ci_record": [float(np.percentile(rec[k], 2.5)),
                              float(np.percentile(rec[k], 97.5))],
                "ci_study": [float(np.percentile(stu[k], 2.5)),
                             float(np.percentile(stu[k], 97.5))]} for k in groups}


out = {"n_records": int(len(df)), "n_studies": int(df["ref"].nunique())}

for tname, y in TARGETS.items():
    print(f"\n===== target: {tname} =====")
    model, best = fit_best(X, y, gref)
    shap = shap_of(model, X)
    shares, mean_abs = shares_of(shap)
    cis = ci_of(shap)

    seed_sh = []
    for s in [7, 2024, 1234, 99]:
        m = xgb.XGBRegressor(**{**FIXED, "random_state": s}, **best).fit(X, y)
        seed_sh.append(shares_of(shap_of(m, X))[0])
    seed_sd = {k: float(np.std([s[k] for s in seed_sh], ddof=1)) for k in shares}

    r2_in = float(model.score(X, y))
    print("params:", best, " in-sample R2=%.3f" % r2_in)
    for k in shares:
        print(f"  {k:13s} share={shares[k]:.3f}  studyCI="
              f"[{cis[k]['ci_study'][0]:.3f},{cis[k]['ci_study'][1]:.3f}]"
              f"  seedSD={seed_sd[k]:.4f}")

    np.savez_compressed(RES / f"shap_{tname}.npz", shap=shap, X=X, y=y,
                        mean_abs=mean_abs, features=np.array(FEATURES))
    out[tname] = {
        "params": best, "in_sample_r2": r2_in,
        "shares": {k: {"share": shares[k], **cis[k], "seed_sd": seed_sd[k]} for k in shares},
        "top_features": {k: float(v) for k, v in
                         pd.Series(mean_abs, index=FEATURES).sort_values(ascending=False).head(15).items()},
    }

# ---------------------------------------------------------------- Robs-specific analyses
y = TARGETS["Robs"]
model_r, best_r = fit_best(X, y, gref)
shap_r = shap_of(model_r, X)
r2_in = float(model_r.score(X, y))

# grouped permutation importance (permute a whole group jointly)
perm = {}
for k, cols in GROUPS.items():
    ii = [FEATURES.index(f) for f in cols]
    drops = []
    for _ in range(20):
        Xp = X.copy()
        Xp[:, ii] = Xp[RNG.permutation(len(Xp))][:, ii]
        drops.append(r2_in - model_r.score(Xp, y))
    perm[k] = float(np.mean(drops))
out["permutation_drop_r2"] = perm

# leave-one-reference-out, holding hyper-parameters fixed
sizes = df.groupby("ref").size().sort_values(ascending=False)
loro = []
for ref in sizes.index[:10]:
    keep = gref != ref
    m = xgb.XGBRegressor(**{**FIXED, "random_state": 42}, **best_r).fit(X[keep], y[keep])
    sh, _ = shares_of(shap_of(m, X[keep]))
    r = {"ref": ref, "title": str(df.loc[df.ref == ref, "ref"].iloc[0]),
         "n_removed": int((~keep).sum())}
    r.update({f"share_{k}": v for k, v in sh.items()})
    loro.append(r)
out["loro"] = loro

# ablations on the Robs model
abl = {}
cols_noCP = [f for f in FEATURES if f != "CP"]
ii = [FEATURES.index(c) for c in cols_noCP]
m = xgb.XGBRegressor(**{**FIXED, "random_state": 42}, **best_r).fit(X[:, ii], y)
g2 = {k: [f for f in v if f != "CP"] for k, v in GROUPS.items()}
abl["drop_CP"] = shares_of(shap_of(m, X[:, ii], cols_noCP), cols_noCP, g2)[0]

mask = y < 98.0
mtr, btr = fit_best(X[mask], y[mask], gref[mask])
sh_tr = shap_of(mtr, X[mask])
sh_tr_g, mi_tr = shares_of(sh_tr)
abl["truncated_robs98"] = {
    "n": int(mask.sum()), "params": btr, "shares": sh_tr_g,
    "top10": {k: float(v) for k, v in pd.Series(mi_tr, index=FEATURES)
              .sort_values(ascending=False).head(10).items()}}
print("\ntruncated shares:", {k: round(v, 3) for k, v in sh_tr_g.items()})

for tag, keepg in [("operation_only", ["operation", "polarization"]),
                   ("chemistry_only", ["chemistry", "structure", "modification"])]:
    cols = [f for c in keepg for f in GROUPS[c]]
    ii = [FEATURES.index(c) for c in cols]
    m, _ = fit_best(X[:, ii], y, gref)
    abl[tag] = {"n_features": len(cols), "in_sample_r2": float(m.score(X[:, ii], y))}
out["ablations"] = abl

# ---------------------------------------------------------------- dependence + design map
dep = {}
for f in ["hydraulicP", "CP", "NaCl_M"]:
    j = FEATURES.index(f)
    dep[f"x_{f}"] = X[:, j]
    dep[f"s_{f}"] = shap_r[:, j]
    for cls in ["chemistry__polyamide", "chemistry__polyvinylalcohol"]:
        dep[f"c_{f}_{cls}"] = X[:, FEATURES.index(cls)]
dep["filt_deadend"] = X[:, FEATURES.index("filt_deadend")]
dep["study_size"] = df["study_size"].to_numpy(float)

dep["cp_A"] = df["CP"].to_numpy(float)
dep["A"] = df["A"].to_numpy(float)

pedges = np.array([0, 5, 10, 15, 18, 22, 30, 45, 70, 105])
nedges = np.array([0, 0.02, 0.04, 0.08, 0.12, 0.2, 0.4, 0.65])
cnt = np.zeros((len(pedges) - 1, len(nedges) - 1))
med = np.full_like(cnt, np.nan)
for i in range(len(pedges) - 1):
    for j in range(len(nedges) - 1):
        s = ((X[:, FEATURES.index("hydraulicP")] >= pedges[i]) &
             (X[:, FEATURES.index("hydraulicP")] < pedges[i + 1]) &
             (X[:, FEATURES.index("NaCl_M")] >= nedges[j]) &
             (X[:, FEATURES.index("NaCl_M")] < nedges[j + 1]))
        cnt[i, j] = s.sum()
        if s.sum() >= 3:
            med[i, j] = np.median(y[s])

xs = df.loc[df.CP.notna()]
out["cp_vs_A_pearson"] = float(np.corrcoef(xs.CP, xs.A)[0, 1])
out["cp_vs_A_spearman"] = float(pd.Series(xs.CP).corr(pd.Series(xs.A.to_numpy()), method="spearman"))
out["cp_derived_share"] = float((df.cp_derived_kf100 == 1).mean())

np.savez_compressed(RES / "design_map.npz", cnt=cnt, median=med,
                    pedges=pedges, nedges=nedges, **dep)
json.dump(out, open(RES / "explain.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

print("\npermutation drop in R2:", {k: round(v, 4) for k, v in
                                    sorted(perm.items(), key=lambda x: -x[1])})
print("CP vs A: pearson %.3f" % out["cp_vs_A_pearson"])
print("\nwritten -> results/shap_Robs.npz, shap_logA.npz, design_map.npz, explain.json")
