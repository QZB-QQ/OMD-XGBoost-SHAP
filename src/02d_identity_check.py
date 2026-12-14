"""
02d_identity_check.py -- is CP an algebraic re-encoding of the target?

For 88 % of the OMD records CP was not measured; it was computed as
    CP = exp(Jw / kf),  kf = 100 L m-2 h-1
Two lines of algebra then give
    Jw = kf ln CP,   A = Jw / (dP - dpi)  ->  A = kf ln(CP) / (dP - dpi)
so a model that sees (CP, dP, c_NaCl) can reconstruct A without any knowledge of
the membrane.  This script measures how exact that reconstruction is.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score

BASE = Path(__file__).resolve().parents[1]
DATA, RES = BASE / "data", BASE / "results"
df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")
g = df["ref"].astype(str).to_numpy()

R, T = 8.314, 298.15
KF = 100.0  # L m-2 h-1, the value assumed when CP is derived


def dpi_bar(c_molL):
    """van 't Hoff osmotic pressure of NaCl in bar (i = 2)."""
    return 2.0 * c_molL * 1000.0 * R * T / 1e5


dP = df["hydraulicP"].to_numpy(float) - dpi_bar(df["NaCl_M"].to_numpy(float))
dP = np.clip(dP, 0.5, None)
lnCP = np.log(np.clip(df["CP"].to_numpy(float), 1.0, None))
A_id = KF * lnCP / dP          # L m-2 h-1 bar-1
J_id = KF * lnCP               # L m-2 h-1

A = df["A"].to_numpy(float)
ok = np.isfinite(A_id) & np.isfinite(A) & (A > 0)


def rep(name, x, y):
    m = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x > 0)
    lx, ly = np.log10(x[m]), np.log10(y[m])
    r = np.corrcoef(lx, ly)[0, 1]
    slope, icpt = np.polyfit(lx, ly, 1)
    print(f"{name:34s} n={m.sum():4d}  r(log10)={r:.4f}  "
          f"slope={slope:.3f}  median factor={10**np.median(np.abs(lx-ly)):.2f}x")
    return float(r), float(np.median(np.abs(lx - ly)))


out = {}
print("=== identity reconstruction (all records) ===")
out["A_from_identity"], out["A_median_factor"] = rep("A  vs  kf ln(CP)/(dP-dpi)", A_id, A)

der = df["cp_derived_kf100"].to_numpy() == 1
print("\n=== restricted to records whose CP was derived (n=%d) ===" % der.sum())
out["A_from_identity_derived"], out["A_median_factor_derived"] = rep(
    "A  vs  kf ln(CP)/(dP-dpi)", A_id[der], A[der])

print("\n=== how much of log10 A is explained ===")
for tag, x in [("identity only (1 number)", A_id),
               ("ln CP alone", KF * lnCP)]:
    m = np.isfinite(x) & (A > 0) & (x > 0)
    r2 = r2_score(np.log10(A[m]), np.log10(x[m]))
    print(f"  log10 A ~ {tag:26s} R2={r2:+.3f}")
    out[f"r2_logA_by_{tag}"] = float(r2)

# three-feature linear model, grouped CV
X3 = np.column_stack([np.nan_to_num(lnCP, nan=0.0), df["hydraulicP"].to_numpy(float),
                      df["NaCl_M"].to_numpy(float),
                      (~np.isfinite(lnCP)).astype(float)])
y = np.log10(A)
yv = y
pred = np.full(len(y), np.nan)
for tr, te in GroupKFold(n_splits=5).split(X3, yv, g):
    Z = np.column_stack([np.ones(len(tr)), X3[tr]])
    coef, *_ = np.linalg.lstsq(Z, yv[tr], rcond=None)
    pred[te] = np.column_stack([np.ones(len(te)), X3[te]]) @ coef
print(f"\n  log10 A ~ [1, ln CP, dP, c] OLS, GroupKFold R2={r2_score(yv, pred):+.4f}")
out["r2_logA_ols3_grouped"] = float(r2_score(yv, pred))

# same three features for log10 B -- should NOT be reconstructable
B = df["B"].to_numpy(float)
yb = np.log10(np.clip(B, 1e-6, None))
predb = np.full(len(yb), np.nan)
for tr, te in GroupKFold(n_splits=5).split(X3, yb, g):
    Z = np.column_stack([np.ones(len(tr)), X3[tr]])
    coef, *_ = np.linalg.lstsq(Z, yb[tr], rcond=None)
    predb[te] = np.column_stack([np.ones(len(te)), X3[te]]) @ coef
print(f"  log10 B ~ [1, ln CP, dP, c] OLS, GroupKFold R2={r2_score(yb, predb):+.4f}  "
      "(B is independent of the identity)")
out["r2_logB_ols3_grouped"] = float(r2_score(yb, predb))

# kf that would be needed to make the identity exact
kf_needed = A * dP / lnCP
print("\n  implied kf = A dP / ln CP : median %.1f, IQR %.1f-%.1f, 5-95%% %.1f-%.1f"
      % (np.nanmedian(kf_needed), *np.nanpercentile(kf_needed, [25, 75]),
         *np.nanpercentile(kf_needed, [5, 95])))
out["kf_implied_median"] = float(np.nanmedian(kf_needed))
out["kf_implied_iqr"] = [float(np.nanpercentile(kf_needed, 25)),
                         float(np.nanpercentile(kf_needed, 75))]
out["n_identity_basis"] = int(ok.sum())
out["share_cp_derived"] = float(der.mean())

np.savez_compressed(RES / "identity.npz", A_id=A_id, A=A, J_id=J_id,
                    lnCP=lnCP, dP=dP, der=der, kf_needed=kf_needed)
json.dump(out, open(RES / "identity_check.json", "w", encoding="utf-8"), indent=2)
print("\nwritten -> results/identity.npz, identity_check.json")
