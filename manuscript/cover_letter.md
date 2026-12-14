# Cover letter

14 December 2026

Dear Editor,

Please consider the enclosed manuscript, **How much of RO/NF rejection is chemistry and how much is operation? A study-grouped re-analysis of 1,075 Open Membrane Database records**, for publication in *Desalination* as a research paper.

The manuscript asks a question that the recent machine-learning literature on membrane performance takes for granted, and answers it with a measurement rather than an opinion: when a model is trained on a pooled database of published RO/NF measurements, what do its feature attributions actually describe?

I rebuild the Open Membrane Database from the raw export — without truncating the target variable, as earlier analyses of the same export did — and evaluate the same features under two validation schemes and three targets. Three results follow, each reproducible from the deposited code.

First, random five-fold cross-validation reports R² = 0.46 for rejection, while grouping the folds by study reports 0.02. Between 60 and 69% of the variance of every performance metric lies between studies. The accuracy that such models report is study identity, not membrane physics.

Second, for 89% of records the concentration-polarisation factor was not measured but computed as exp(Jw/kf) with a single assumed kf. Inverting that identity recovers the reported water permeability with r = 0.92 and a median error of 2.2%, so CP — routinely the top-ranked feature in studies of this kind — re-encodes the flux it is meant to explain. With CP removed, no target is predictable across studies.

Third, the chemistry-versus-operation split that motivates this literature is not identifiable. The study-bootstrap intervals span 16 to 23 percentage points, the two sides are not independent, and deleting one 48-record study moves the chemistry share from 34% to 9%.

A negative result places an obligation on its authors, and I have tried to meet it. The paper does not stop at the critique. It separates three uses of a pooled database that remain safe — within-study comparisons, study-level meta-analysis, and hypothesis generation about which descriptors are worth recording — from two that do not, and it proposes a seven-item reporting standard: group the folds by study, report a study-level interval, keep derived features out of the explanation, show the design grid beside every dependence plot, always report a median baseline, never truncate the target silently, and store provenance fields in the database itself. Applied to the OMD, those practices turn an over-confident attribution into a defensible one.

I believe the work suits *Desalination* because the journal publishes precisely the analyses the paper tests, and because its readership uses the numbers examined here — a reported R² of 0.5 for rejection prediction, or a SHAP ranking that puts polarisation first — to decide which membranes to make next. The rebuilt corpus, the code that reproduces every figure and table, and the raw SHAP matrices are openly archived (Zenodo, doi:10.5281/zenodo.23618722) and mirrored on GitHub.

The manuscript is original, has not been published elsewhere, and is not under consideration by another journal. It is a single-author contribution, and the author declares no competing financial or personal interests.

Thank you for your consideration.

Yours sincerely,

Zibo Qin

School of Chemistry and Chemical Engineering, Xi'an Shiyou University, Xi'an 710065, China

E-mail: 3181045133@qq.com

Suggested reviewers: (to be completed before submission)
