"""
05_tables.py -- manuscript tables (also written as CSV for the SI).
Plain-unicode labels only: the document is Word, not LaTeX.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

BASE = Path(__file__).resolve().parents[1]
DATA, RES, TAB = BASE / "data", BASE / "results", BASE / "tables"
TAB.mkdir(exist_ok=True)

df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")
meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
ex = json.load(open(RES / "explain.json", encoding="utf-8"))
idc = json.load(open(RES / "identity_check.json", encoding="utf-8"))
tp = pd.read_csv(RES / "target_probe2.csv")
cv = pd.read_csv(RES / "cv_results.csv")
N = len(df)


def rule(cell, edge="bottom", sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:color"), "000000")
    borders.append(el)
    tcPr.append(borders)


def make_table(doc, header, rows, widths=None, caption=None, note=None, fs=8.5):
    if caption:
        p = doc.add_paragraph()
        r = p.add_run(caption)
        r.bold = True
        r.font.size = Pt(9)
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(fs)
        p.paragraph_format.space_after = Pt(1)
        rule(c, "top", 10)
        rule(c, "bottom", 6)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v))
            r.font.size = Pt(fs)
            p.paragraph_format.space_after = Pt(0.5)
    for c in t.rows[-1].cells:
        rule(c, "bottom", 10)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if note:
        p = doc.add_paragraph()
        r = p.add_run(note)
        r.font.size = Pt(7.5)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(8)


doc = Document()
doc.styles["Normal"].font.name = "Times New Roman"
doc.styles["Normal"].font.size = Pt(10)
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = sec.bottom_margin = Cm(2.2)

# ---------------------------------------------------------------- Table 1
rows = [["Records / references", f"{N} / {df['ref'].nunique()}"],
        ["Records per reference, median (range)",
         f"{df.groupby('ref').size().median():.0f} "
         f"({df.groupby('ref').size().min()}\u2013{df.groupby('ref').size().max()})"]]
for pre, title in [("chemistry__", "Chemistry"),
                   ("structure__", "Structure"),
                   ("modification__", "Modification")]:
    cols = [c for c in df.columns if c.startswith(pre)]
    cols = sorted(cols, key=lambda c: -df[c].sum())
    rows.append([title, ""])
    for c in cols:
        n = int(df[c].sum())
        rows.append([f"    {c.split('__')[1].replace('_', ' ')}", f"{n} ({100*n/N:.0f}%)"])
rows.append(["Filtration mode", ""])
for c, lab in [("filt_crossflow", "cross-flow"), ("filt_deadend", "dead-end"),
               ("filt_not_recorded", "not recorded")]:
    rows.append([f"    {lab}", f"{int(df[c].sum())} ({100*df[c].mean():.0f}%)"])
rows.append(["Concentration polarisation", ""])
for c, lab in [("cp_derived_kf100", "derived, k_f = 100 L m-2 h-1"),
               ("cp_as_reported", "reported by the authors"),
               ("cp_not_recorded", "not recorded"),
               ("cp_missing", "missing after quality control")]:
    rows.append([f"    {lab}", f"{int(df[c].sum())} ({100*df[c].mean():.0f}%)"])

make_table(doc, ["Corpus property", "Records"], rows, widths=[10.6, 4.2],
           caption="Table 1. Composition of the re-built OMD corpus.",
           note="Percentages are of the 1,075 records. Source fields that hold several "
                "comma- or bracket-separated values were expanded to binary indicators; "
                "classes present in fewer than 15 records were merged into \u201cother\u201d "
                "(full list in the SI). Pressure and salinity distributions are shown in Fig. 1.")

# ---------------------------------------------------------------- Table 2
rows = []
for m, lab in [("XGBoost", "XGBoost"), ("RandomForest", "Random forest"),
               ("Ridge", "Ridge"), ("Median-baseline", "Median baseline")]:
    v = cv[(cv.model == m) & (cv.subset == "full")]
    r = v[v.scheme == "random_"].iloc[0]
    g = v[v.scheme == "grouped"].iloc[0]
    rows.append([lab, f"{r.r2_mean:.2f} \u00b1 {r.r2_sd:.2f}", f"{r.rmse_mean:.1f}",
                 f"{g.r2_mean:.2f} \u00b1 {g.r2_sd:.2f}", f"{g.rmse_mean:.1f}"])
make_table(doc, ["Model", "Random 5-fold R\u00b2", "RMSE", "Study-grouped 5-fold R\u00b2", "RMSE"],
           rows, widths=[4.2, 4.2, 2.2, 4.8, 2.2],
           caption="Table 2. Out-of-fold performance for rejection (n = 1,075).",
           note="Mean \u00b1 s.d. over three seeds. RMSE in percentage points of rejection. "
                "Hyper-parameters were tuned by an inner grid search on the training folds only.")

# ---------------------------------------------------------------- Table 3
rows = []
for tgt, lab in [("Robs", "R_obs (%)"), ("log10A", "log10 A (L m-2 h-1 bar-1)"),
                 ("log10B", "log10 B (L m-2 h-1)")]:
    for fs, fsl in [("all", "all 29 features"),
                    ("descriptors+recording", "membrane descriptors + recording"),
                    ("recording_only", "recording metadata only")]:
        r = tp[(tp.target == tgt) & (tp.features == fs)]
        rows.append([lab if fs == "all" else "", fsl,
                     f"{r[r.validation=='KFold'].r2.iloc[0]:.2f}",
                     f"{r[r.validation=='GroupKFold'].r2.iloc[0]:.2f}"])
make_table(doc, ["Target", "Feature set", "Random 5-fold R\u00b2", "Grouped 5-fold R\u00b2"],
           rows, widths=[4.0, 6.6, 3.4, 3.4],
           caption="Table 3. Predictability as a function of the validation scheme and of the feature set.",
           note="XGBoost with fixed hyper-parameters, mean of three seeds. Grouping is by "
                "reference, so no study contributes to both training and test folds.")

# ---------------------------------------------------------------- Table 4
order = [("operation", "Operation"), ("polarization", "Polarisation (CP)"),
         ("chemistry", "Chemistry"), ("structure", "Structure"),
         ("modification", "Modification"), ("recording", "Recording metadata")]
rows = []
for k, lab in order:
    s = ex["Robs"]["shares"][k]
    rows.append([lab, f"{100*s['share']:.1f}",
                 f"{100*s['ci_study'][0]:.1f}\u2013{100*s['ci_study'][1]:.1f}",
                 f"{100*s['seed_sd']:.1f}",
                 f"{ex['permutation_drop_r2'][k]:.2f}"])
make_table(doc, ["Feature group", "Share of mean |SHAP| (%)", "95% CI (study bootstrap)",
                 "s.d. over seeds (pp)", "Loss of R\u00b2 when permuted"],
           rows, widths=[4.6, 4.4, 4.0, 3.0, 3.2],
           caption="Table 4. Attribution shares for the rejection model, with uncertainty.",
           note="The 95% interval resamples the 187 references rather than the 1,075 records, "
                "because records from one study are not independent. The last column is the "
                "in-sample loss of fit when the whole group is permuted jointly (mean of 20 draws).")

# ---------------------------------------------------------------- Table 5
rows = [
    ["CP derived as exp(J_w/k_f), one assumed k_f",
     f"{100*idc['share_cp_derived']:.0f}% of records",
     "CP is a re-encoding of water flux, not an independent variable"],
    ["A rebuilt as k_f ln(CP)/(dP - dpi)",
     f"r = {idc['A_from_identity_derived']:.2f}, median error "
     f"{100*idc['A_median_factor_derived']:.1f}%",
     "a three-number identity replaces the measurement"],
    ["k_f implied by A dP/ln(CP)",
     f"median {idc['kf_implied_median']:.0f} "
     f"[{idc['kf_implied_iqr'][0]:.0f}\u2013{idc['kf_implied_iqr'][1]:.0f}]",
     "confirms the assumed value was used to manufacture CP"],
]
make_table(doc, ["Diagnostic", "Result", "Consequence"], rows, widths=[6.4, 4.4, 6.2],
           caption="Table 5. Diagnostics of the concentration-polarisation feature.",
           note="Computed on records flagged as derived. dpi is the van \u2019t Hoff osmotic "
                "pressure of the feed at 298 K (i = 2). The identity needs no membrane property.")

doc.save(TAB / "tables.docx")
print("tables written ->", TAB / "tables.docx")
