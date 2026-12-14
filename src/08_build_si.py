"""
08_build_si.py -- supporting information for the V2 manuscript.
S1 feature groups, S2 folded classes, S3 largest studies, S4 full metric tables,
S5 reproduction instructions.
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

BASE = Path(__file__).resolve().parents[1]
meta = json.load(open(BASE / "data" / "dataset_meta.json", encoding="utf-8"))
df = pd.read_csv(BASE / "data" / "omd_v2.csv")

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10.5)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.3)
    s.top_margin = s.bottom_margin = Cm(2.2)


def h(text, size=12):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True


def para(text, size=10, italic=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.italic = italic
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def table(rows, widths=None, size=8.5):
    t = doc.add_table(rows=0, cols=len(rows[0]))
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            par = cells[ci].paragraphs[0]
            par.paragraph_format.space_after = Pt(0.5)
            r = par.add_run(str(val))
            r.font.size = Pt(size)
            r.bold = ri == 0
    if widths:
        for ci, w in enumerate(widths):
            for row in t.rows:
                row.cells[ci].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


h("Supporting Information", 14)
para("How much of RO/NF rejection is chemistry and how much is operation? "
     "A study-grouped re-analysis of 1,075 Open Membrane Database records")
para("Zibo Qin, Xi'an Shiyou University")

h("S1. Feature groups")
rows = [["Group", "Feature", "Type", "Records non-missing"]]
for g, feats in meta["groups"].items():
    for f in feats:
        kind = "continuous" if df[f].nunique() > 2 else "binary indicator"
        rows.append([g, f, kind, int(df[f].notna().sum())])
table(rows, widths=[2.6, 6.2, 2.6, 3.0])
para("Water permeability, salt permeability and real rejection are present in the data file but never enter the "
     "model, because they determine the target algebraically. Pressure, salinity and CP are the only continuous "
     "inputs; every chemistry, structure and modification variable is a binary indicator.", size=8.5, italic=True)

h("S2. Classes folded into the 'other' category")
rows = [["Family", "Source class", "Records"]]
for fam, d in meta["folded_into_other"].items():
    for k, v in sorted(d.items(), key=lambda kv: -kv[1]):
        rows.append([fam, k, v])
table(rows, widths=[3.0, 7.0, 3.0])
para("Classes with fewer than 15 records were merged, so that no indicator rests on one or two papers. "
     "The merge keeps the family (chemistry, structure) but discards the subclass.", size=8.5, italic=True)

h("S3. Largest studies in the corpus")
cnt = df.groupby("ref").size().sort_values(ascending=False).head(20)
rows = [["Rank", "Reference identifier", "Records", "Share of corpus"]]
for i, (ref, n) in enumerate(cnt.items(), 1):
    rows.append([i, ref[:60], int(n), f"{100*n/len(df):.1f}%"])
table(rows, widths=[1.4, 9.0, 2.0, 3.0])
tot = cnt.sum()
para(f"The twenty largest studies contribute {tot} records ({100*tot/len(df):.1f}% of the corpus). "
     f"The median study contributes {int(df.groupby('ref').size().median())} records and "
     f"{int((df.groupby('ref').size() == 1).sum())} studies contribute a single record.",
     size=8.5, italic=True)

h("S4. Full cross-validation results")
cv = pd.read_csv(BASE / "results" / "cv_results.csv")
keep = [c for c in ["scheme", "subset", "model", "r2_mean", "r2_sd", "rmse_mean", "mae_mean"] if c in cv.columns]
rows = [["Subset", "Scheme", "Model", "n", "R2", "s.d.", "RMSE", "MAE"]]
for _, r in cv.iterrows():
    rows.append([r["subset"], r["scheme"], r["model"], int(r["n"]),
                 f"{r['r2_mean']:.3f}", f"{r['r2_sd']:.3f}",
                 f"{r['rmse_mean']:.2f}", f"{r['mae_mean']:.2f}"])
table(rows, widths=[3.4, 3.4, 4.0, 1.8, 1.6, 1.8, 1.8])

h("S5. Target probe: pooled out-of-fold R2 by target and feature set")
probe = pd.read_csv(BASE / "results" / "target_probe2.csv")
rows = [["Target", "Feature set", "Features", "Scheme", "R2"]]
for _, r in probe.iterrows():
    rows.append([r["target"], r["features"], int(r["n_features"]), r["validation"],
                 f"{r['r2']:.3f}"])
table(rows, widths=[3.0, 5.5, 2.0, 3.2, 2.0])

h("S6. Regime errors of the grouped rejection model")
re_ = pd.read_csv(BASE / "results" / "regime_errors.csv")
rows = [["Rejection regime (%)", "Records", "MAE (pp)", "Bias (pp)"]]
for _, r in re_.iterrows():
    rows.append([r["regime"], int(r["n"]), f"{r['mae']:.2f}", f"{r['bias']:+.2f}"])
table(rows, widths=[5.0, 3.0, 3.0, 3.0])
para("The grouped model is accurate where almost every record already lies, and useless where failures occur. "
     "This is the practical consequence of a corpus whose between-study variance dominates.", size=8.5, italic=True)

h("S7. Reproduction")
ll = [
    "Run the scripts in order from the V2 folder with a Python 3.12 environment containing xgboost, scikit-learn, "
    "pandas, numpy, scipy, shap and matplotlib.",
    "01_build_dataset.py reads the raw Open Membrane Database export and writes data/omd_v2.csv and "
    "data/dataset_meta.json. It prints the full filtering log.",
    "02_train_evaluate.py produces results/cv_results.csv; 02c_probe_targets.py produces results/target_probe2.csv "
    "and results/variance_decomp.json; 02d_identity_check.py produces results/identity_check.json.",
    "03_explain.py produces results/explain.json, the SHAP matrices and the ablation study; 04_figures.py redraws "
    "Figures 1-6; 05_tables.py rebuilds the tables; 06_check_refs.py re-verifies every reference against Crossref.",
    "07_build_docx.py converts manuscript/manuscript.md into the submission document; 08_build_si.py produces "
    "this file.",
]
for i, s in enumerate(ll, 1):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(s)
    r.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(2)

out = BASE / "manuscript" / "Supporting_Information_V2.docx"
doc.save(out)
print("written ->", out)
