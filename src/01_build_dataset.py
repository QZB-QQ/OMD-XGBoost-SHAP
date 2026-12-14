"""
01_build_dataset.py  --  OMD data rebuild (v2)

Rebuilds the modelling table directly from the raw Open Membrane Database export
(OMD_RO_2026-10-21.csv).  Differences from the v1 pipeline are documented in the
V2 README; the two that matter scientifically are:

  * NO selection on the dependent variable.  v1 kept only Robs < 98 %, which
    removed essentially every commercial RO membrane and made the "RO/NF" claim
    untenable.  v2 keeps the full rejection range.
  * Every row is mapped by EXPLICIT column name (v1 lost one row to a
    position-based shift, id 907).

All paths are derived from this file's location, so the project can be moved.
"""
import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]          # ...\V2_<...>\
ROOT = BASE.parent                                   # ...\SHAP\
RAW = ROOT / "OMD_RO_2026-10-21.csv"
OUT = BASE / "data"
OUT.mkdir(parents=True, exist_ok=True)

LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


# ----------------------------------------------------------------------------- helpers
def parse_list(cell):
    """OMD stores multi-label cells as strings like '["Polyamide", "Other"]'."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    s = str(cell).strip()
    if not s or s.lower() == "nan":
        return []
    if s.startswith("["):
        try:
            v = ast.literal_eval(s)
            return [str(x).strip() for x in v if str(x).strip()]
        except Exception:
            pass
    return [p.strip() for p in re.split(r"[;,]", s) if p.strip()]


def slug(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


raw = pd.read_csv(RAW, encoding="latin-1")
log(f"[0] raw export: {raw.shape[0]} rows x {raw.shape[1]} cols, "
    f"{raw['reportReference'].nunique()} distinct references")

df = pd.DataFrame(index=raw.index)

# ----------------------------------------------------------------------------- numeric core
df["id"] = raw["id"].astype(int)
df["ref"] = raw["reportReference"].astype(str)
df["year"] = pd.to_numeric(raw["reportYear"], errors="coerce")
df["Robs"] = pd.to_numeric(raw["Robs"], errors="coerce")
df["hydraulicP"] = pd.to_numeric(raw["hydraulicP"], errors="coerce")
df["NaCl_M"] = pd.to_numeric(raw["NaCl conc (M)"], errors="coerce")
df["CP"] = pd.to_numeric(raw["CP"], errors="coerce")
df["A"] = pd.to_numeric(raw["A"], errors="coerce")
df["B"] = pd.to_numeric(raw["B"], errors="coerce")
df["Rreal"] = pd.to_numeric(raw["Rreal"], errors="coerce")
df["osmoticP"] = pd.to_numeric(raw["osmoticP"], errors="coerce")
df["filtrationMode"] = raw["filtrationMode"].astype(str).str.strip()
df["cpMode"] = raw["cpMode"].astype(str).str.strip()

# ----------------------------------------------------------------------------- step 1: unit repair
# Six OMD records report rejection as a fraction (0.869 ... 0.992) instead of %.
# Repair BEFORE any filtering, so that no rule is applied to mixed units.
frac = df["Robs"] <= 1.0
log(f"[1] Robs reported as fraction (<1): {int(frac.sum())} rows -> multiplied by 100 "
    f"(values {sorted(df.loc[frac, 'Robs'].round(3).tolist())})")
df.loc[frac, "Robs"] = df.loc[frac, "Robs"] * 100.0
log(f"    minimum Robs after unit repair: {df['Robs'].min():.2f} %")

# ----------------------------------------------------------------------------- step 2: validity screen
before = len(df)
df = df[df["Robs"].notna() & df["Robs"].between(0, 100, inclusive="right")]
log(f"[2] drop Robs outside (0, 100]: {before - len(df)} rows")

before = len(df)
df = df[df["hydraulicP"].notna() & (df["hydraulicP"] > 0)]
log(f"[3] drop non-positive / missing hydraulic pressure: {before - len(df)} rows")

before = len(df)
df = df[df["NaCl_M"].notna() & (df["NaCl_M"] > 0)]
log(f"[4] drop non-positive / missing NaCl concentration: {before - len(df)} rows")

before = len(df)
df = df[df["A"].notna() & (df["A"] > 0) & df["B"].notna() & (df["B"] > 0)]
log(f"[5] drop non-positive / missing A or B (physically invalid transport): {before - len(df)} rows")

# CP: 20 rows report nothing, a handful report impossible values.  Keep them as NaN
# (XGBoost routes missing values natively; imputation would create a fake "normal" CP).
bad_cp = df["CP"].notna() & ((df["CP"] <= 0) | (df["CP"] > 6))
df.loc[bad_cp, "CP"] = np.nan
log(f"[6] CP set to missing when <=0 or >6: {int(bad_cp.sum())} rows; "
    f"CP missing total: {int(df['CP'].isna().sum())} rows")

dupe = df.duplicated(subset=["ref", "hydraulicP", "NaCl_M", "Robs", "A", "B"], keep="first")
log(f"[7] exact duplicate records removed: {int(dupe.sum())}")
df = df[~dupe]

log(f"[8] analysis set: {len(df)} records from {df['ref'].nunique()} references")

# ----------------------------------------------------------------------------- step 3: categorical features
# Multi-label cells are expanded to binary indicators.  Levels with fewer than
# MIN_LEVEL records are folded into the "other" indicator of their own family, so
# that no dummy is supported by one or two papers only.
MIN_LEVEL = 15
MERGED = {
    "Cellulose acetate": "Cellulose ester",
    "Cellulose triacetate": "Cellulose ester",
    "Polyethersulfone": "Polysulfone",
    "Metal-organic framework": "MOF",
    "Polydopamine": None,
    "Carbon nanotube": None,
}
FIXED = {
    "structure": ["Polymeric TFC", "TFN / Hybrid", "Asymmetric", "Inorganic", "Other"],
}

FOLDED, COUNTS = {}, {}
for fam in ("structure", "chemistry", "modification"):
    labels = raw.loc[df.index, fam].apply(parse_list)
    cnt = Counter(lab for row in labels for lab in row)
    COUNTS[fam] = dict(cnt)

    if fam in FIXED:
        levels = [slug(x) for x in FIXED[fam]]
        FOLDED[fam] = {}
    else:
        keep = {lab for lab, c in cnt.items() if c >= MIN_LEVEL and lab != "Other"}
        FOLDED[fam] = {lab: c for lab, c in cnt.items() if lab not in keep}
        levels = sorted({slug(MERGED.get(lab) or lab) for lab in keep} | {"other"})

    for lv in levels:
        df[f"{fam}__{lv}"] = 0

    for i, row in labels.items():
        add = set()
        for lab in row:
            if fam in FIXED:
                add.add(slug(lab))
            elif lab in keep:
                add.add(slug(MERGED[lab]) if MERGED.get(lab) else slug(lab))
            else:
                add.add("other")
        for lv in add:
            c = f"{fam}__{lv}"
            if c in df.columns:
                df.at[i, c] = 1
    log(f"[9] {fam}: {len(levels)} indicators {levels}")

# filtration mode (operational) + recording metadata
df["filt_crossflow"] = (df["filtrationMode"] == "Cross-flow").astype(int)
df["filt_deadend"] = (df["filtrationMode"] == "Dead-end").astype(int)
df["filt_not_recorded"] = (~df["filtrationMode"].isin(["Cross-flow", "Dead-end"])).astype(int)

df["cp_as_reported"] = (df["cpMode"] == "As reported").astype(int)
df["cp_derived_kf100"] = (df["cpMode"] == "CP calculated assuming kf = 100").astype(int)
df["cp_not_recorded"] = (df["cpMode"] == "Not available").astype(int)
df["cp_missing"] = df["CP"].isna().astype(int)

# ----------------------------------------------------------------------------- step 4: feature groups
GROUPS = {
    "operation": ["hydraulicP", "NaCl_M", "filt_crossflow", "filt_deadend"],
    "polarization": ["CP"],
    "chemistry": sorted(c for c in df if c.startswith("chemistry__")),
    "structure": sorted(c for c in df if c.startswith("structure__")),
    "modification": sorted(c for c in df if c.startswith("modification__")),
    "recording": ["cp_as_reported", "cp_derived_kf100", "cp_not_recorded", "cp_missing",
                  "filt_not_recorded"],
}
FEATURES = [c for g in GROUPS.values() for c in g]
assert len(FEATURES) == len(set(FEATURES))

# ----------------------------------------------------------------------------- step 5: leakage guards
DROP_LEAK = ["A", "B", "Rreal", "osmoticP", "Pw", "Ps", "pwPs", "AB", "thickness",
             "roughness", "CA", "pH", "name", "reportTitle", "reportAuthor", "year",
             "filtrationMode", "cpMode"]
log(f"[10] excluded as target-leakage / post-hoc / >=65% missing: {DROP_LEAK}")
log("[11] note: A, B enter the target by construction (Robs = f(A, B, dP, CP)); "
    "Rreal is the OMD model output = target.  None may be used as a feature.")

df["study_size"] = df.groupby("ref")["id"].transform("size")

# ----------------------------------------------------------------------------- write
# A, B and Rreal are carried for diagnostics only (e.g. the CP <-> A correlation
# that motivates treating CP as a derived feature); they are NOT in FEATURES.
keep = ["id", "ref", "year", "study_size", "Robs", "hydraulicP", "NaCl_M", "CP",
        "A", "B", "Rreal"]
keep += [f for f in FEATURES if f not in keep]          # no duplicated labels
keep = list(dict.fromkeys(keep))
out = df[keep].reset_index(drop=True)
out.to_csv(OUT / "omd_v2.csv", index=False, encoding="utf-8-sig")

meta = {
    "n_records": int(len(out)),
    "n_references": int(out["ref"].nunique()),
    "robs": {"min": float(out.Robs.min()), "p25": float(out.Robs.quantile(.25)),
             "median": float(out.Robs.median()), "mean": float(out.Robs.mean()),
             "sd": float(out.Robs.std(ddof=1)), "max": float(out.Robs.max())},
    "groups": GROUPS,
    "features": FEATURES,
    "flow": LOG,
    "folded_into_other": FOLDED,
    "level_counts": COUNTS,
}
with open(OUT / "dataset_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

log("\n--- target ---")
log(out.Robs.describe().round(2).to_string())
log(f"records with Robs > 99: {(out.Robs > 99).sum()}  ({100*(out.Robs > 99).mean():.1f}%)")
log(f"records with Robs > 98: {(out.Robs > 98).sum()}  ({100*(out.Robs > 98).mean():.1f}%)")
log(f"largest single study: {out.study_size.max()} rows "
    f"({100*out.study_size.max()/len(out):.1f}%)")
log(f"features: {len(FEATURES)}")
print("\nwritten ->", OUT / "omd_v2.csv")
