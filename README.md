# Study-grouped re-analysis of the Open Membrane Database

Code and data for:

> **How much of RO/NF rejection is chemistry and how much is operation?
> A study-grouped re-analysis of 1,075 Open Membrane Database records**
> Zibo Qin, School of Chemistry and Chemical Engineering, Xi'an Shiyou University

## What this repository contains

A re-build of the Open Membrane Database (OMD) corpus from the raw export, and an
audit of what machine-learned feature attributions computed on that corpus can
support.

The headline result is negative and reproducible: **random cross-validation on a
pooled membrane database measures study identity, not membrane physics.**

| validation | XGBoost R² | Random forest R² |
| --- | --- | --- |
| random 5-fold | 0.46 | 0.50 |
| 5-fold grouped by reference | 0.02 | 0.12 |
| median baseline | −0.13 | −0.13 |

Three findings are developed in the manuscript:

1. **Between-study variance dominates.** 60% (rejection), 69% (water
   permeability) and 68% (salt permeability) of the total sum of squares lies
   between studies.
2. **CP is an algebraic re-encoding of flux.** For 89% of records the
   concentration-polarisation factor is not measured but computed as
   `exp(Jw/kf)` with `kf = 100 L m⁻² h⁻¹ bar⁻¹`. Inverting the identity recovers
   the reported water permeability with r = 0.92 and a median error of 2.2%.
3. **The chemistry/operation split is not identifiable.** Operation and
   chemistry take 32% and 34% of the mean absolute SHAP value, but the
   95% interval spans 16–23 percentage points, and deleting one 48-record study
   moves the chemistry share from 34% to 9%.

## Repository layout

```
data/       omd_v2.csv (1,075 × 41), dataset_meta.json (feature groups, build log)
src/        01–08, the full pipeline (no non-ASCII paths, no hard-coded absolutes)
results/    every number quoted in the paper: CV, probes, SHAP matrices, ablations
figures/    fig1–fig6, 300 dpi PNG
tables/     table1_corpus.csv, table5_cp_diagnostics.csv, tables.docx
manuscript/ manuscript.md (source), Manuscript_V2.docx, Supporting_Information_V2.docx
```

## Reproduction

Requires Python 3.12 with `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`,
`shap`, `matplotlib`, `python-docx`.

```bash
# 01 needs the raw OMD export next to the repository root:
#   OMD_RO_2026-10-21.csv  (export of https://www.openmembranedatabase.org, 1,090 rows)
python src/01_build_dataset.py      # -> data/omd_v2.csv, data/dataset_meta.json
python src/02_train_evaluate.py     # -> results/cv_results.csv, regime_errors.csv
python src/02b_probe.py             # -> results/target_probe.csv
python src/02c_probe_targets.py     # -> results/target_probe2.csv, variance_decomp.json
python src/02d_identity_check.py    # -> results/identity_check.json
python src/03_explain.py            # -> results/explain.json, shap_*.npz
python src/04_figures.py            # -> figures/
python src/05_tables.py             # -> tables/
python src/06_check_refs.py         # -> results/ref_candidates.json (Crossref check)
python src/07_build_docx.py         # -> manuscript/Manuscript_V2.docx
python src/08_build_si.py           # -> manuscript/Supporting_Information_V2.docx
```

All randomness is seeded (42, 7, 2024). Hyper-parameters are tuned by an inner
grid search inside each outer fold, so no information from a test fold reaches
the model.

## Data provenance

The corpus is derived from the Open Membrane Database (Ritt et al., *J. Membr.
Sci.* 2022, 641, 119927). Two deliberate departures from earlier analyses of the
same export:

* **No truncation of the target.** Every record in (0, 100] % is kept. Cutting
  the corpus at `Robs < 98%` to isolate NF behaviour discards 526 of 1,075
  records and removes essentially every commercial RO membrane.
* **Records are grouped by reference** in cross-validation, so a study never
  contributes to both training and test folds.

## Version note

The `v1.0.0` tag contains an earlier analysis of the same database. Its reported
cross-validated R² (0.48) could not be reproduced from the data file it shipped,
and its published dataset was not produced by the cleaning rules in its own
report. It is kept for provenance only; this branch supersedes it.

## License

Code: MIT. Data: subject to the OMD's own terms.
