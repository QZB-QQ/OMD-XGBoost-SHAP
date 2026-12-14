# How much of RO/NF rejection is chemistry and how much is operation? A study-grouped re-analysis of 1,075 Open Membrane Database records

Zibo Qin

School of Chemistry and Chemical Engineering, Xi'an Shiyou University, Xi'an 710065, China

Corresponding author. E-mail: 3181045133@qq.com

## Abstract

Machine-learned attributions are increasingly used to explain reverse osmosis and nanofiltration performance, and the Open Membrane Database (OMD) has become their standard training set. We ask whether such attributions are identifiable, using 1,075 OMD records drawn from 187 independent studies. Three results follow. First, the corpus is dominated by study-level offsets: 60, 69 and 68% of the total variance of salt rejection, water permeability and salt permeability respectively lies between studies, so records from one laboratory are not exchangeable with records from another. Random five-fold cross-validation returns R² = 0.46 for rejection, but grouping the folds by study returns R² = 0.02; the difference is study identity, not membrane physics. Second, for 89% of records the concentration-polarisation factor was not measured but computed as exp(Jw/kf) with a single assumed kf. The value of kf implied by the data is 104 [101-121], and the same identity rebuilds water permeability from CP, pressure and salinity with a median error of 2.2% and r = 0.92, so CP re-encodes the water flux it is meant to explain. Third, once CP is excluded, no target is predictable across studies (R² below zero for all three). Attribution shares inherit this fragility: operation and chemistry take 32% and 34% of the mean absolute SHAP value, with study-bootstrap intervals that span 16 to 23 percentage points, and deleting the largest single study moves chemistry from 34% to 9%. Attributions computed on pooled membrane databases therefore describe the corpus rather than the membranes. We close with a reporting standard that would make such claims falsifiable.

KEYWORDS: reverse osmosis; nanofiltration; explainable machine learning; SHAP; Open Membrane Database; cross-validation

## Highlights

HL: 1,075 OMD records from 187 studies, re-built without truncating the target variable.
HL: Random cross-validation gives R² = 0.46; grouping folds by study gives 0.02.
HL: For 89% of records CP is exp(Jw/100), so CP re-encodes water flux instead of resolving it.
HL: With CP removed, no target is predictable across studies (R² below zero).
HL: The chemistry/operation split is not identifiable: one study moves it from 34% to 9%.

PAGEBREAK

## 1. Introduction

Reverse osmosis (RO) and nanofiltration (NF) dominate desalination and water reuse, and their performance is set by two things that are hard to separate in practice: the chemistry and structure of a thin selective layer, and the operating conditions under which that layer is exercised [1,2]. The separation literature has spent two decades mapping the trade-off between water permeability and salt rejection [3,4], and the search for membranes that escape that trade-off is now one of the central problems of the field [5]. A question that keeps returning, in review meetings and in papers, is how much of the observed performance belongs to the material and how much to the way the material was tested.

Data-driven answers to that question have become popular, and they all rest on the same kind of object: a pooled database of published measurements, with membrane descriptors and operating conditions as inputs and a performance metric as the target. The Open Membrane Database (OMD) is the most carefully curated such resource [6]. It collects water permeability, salt permeability and observed rejection for RO and NF membranes, together with chemistry, structure and modification labels and a record of the filtration protocol. It has been used to relate synthesis conditions to performance, to benchmark new materials against a common baseline, and, increasingly, to train models whose feature attributions are read as mechanistic statements.

Reading attributions as mechanism is a strong move, and it is worth stating precisely what it assumes. It assumes that the records are independent draws from a common population, so that a model fitted to 80% of them says something about the remaining 20%; that the features carry the information they are named after; and that the attribution is stable under the modelling choices an analyst is free to make. The move has also been made repeatedly and recently: the same combination of database records, gradient-boosted trees and SHAP has been used to rank structural and operating parameters for thin-film nanocomposite and loose nanofiltration membranes [17-19], and critical reviews of machine learning in membrane science have begun to ask what such rankings can bear [20]. Where the explanation itself is the deliverable, an interpretable model is often the better choice [13]. Each assumption can fail, and each failure has a name in the machine-learning literature: dependence between records is handled by grouped cross-validation [14], leakage through the target is a recognised form of optimistic bias [15], and model-selection bias in error estimates is old news [16]. What has not been done is to check these assumptions on a membrane database and to say what survives.

This paper does that check for the OMD. We rebuild the corpus from the raw export rather than from any intermediate file, deliberately refuse to truncate the target, and evaluate the same feature set under two validation schemes and three targets. We then examine the one feature that turns out to decide everything, the concentration-polarisation factor CP, and show that for most records it is not a measurement at all but an algebraic function of the water flux. Finally we quantify how much of the operation-versus-chemistry split survives honest uncertainty, and which single study controls it. The conclusions are negative for the specific claims that motivated this kind of analysis, but they are constructive for the database: every failure we find has a cheap fix, and we list them.

## 2. Data and methods

### 2.1 Corpus construction

The raw export (21 October 2026) contains 1,090 rows from 187 references. Columns were mapped by name, never by position, because the export contains duplicated and reordered columns that make positional mapping silently wrong. Fields holding several values (chemistry classes, modification routes) were parsed as lists and expanded into binary indicators.

Five decisions differ from common practice. First, six records report rejection as a fraction (0.869-0.992) rather than a percentage; these were multiplied by 100, and the conversion was applied before any other filter. Second, no record was removed on the basis of its rejection value. Truncating the target, for example keeping only records below 98% rejection to isolate NF behaviour, conditions the sample on the dependent variable, changes the variance the model is asked to explain and deletes essentially every commercial RO membrane, whose rejection lies between 99.4 and 99.8%. Third, records with CP outside (0, 6] were set to missing rather than imputed, and 27 such records remain missing; CP is discussed separately in Section 3.3. Fourth, no outlier removal was applied to permeability; values are retained and their influence is examined by leaving studies out. Fifth, 15 exact duplicates were dropped. The result is 1,075 records from 187 studies (Table 1).

Classes represented by fewer than 15 records were merged into an "other" category of the same family, so that no indicator is supported by one or two papers; the merge list is given in the Supporting Information. The final design matrix has 29 binary or continuous features in six groups: operation (pressure, salinity, filtration mode), polarisation (CP), chemistry, structure, modification, and recording metadata. Recording metadata comprises the indicators that say how the record was reported, for instance whether CP was measured, derived or absent. Water permeability A, salt permeability B and the real rejection Rreal are carried in the file for diagnostics but never enter the model, because A and B determine rejection algebraically and would leak the target.

TABLE: Table 1. Composition of the re-built OMD corpus.
| Corpus property | Records |
| --- | --- |
| Records / references | 1,075 / 187 |
| Records per reference, median (range) | 4 (1-48) |
| Chemistry: polyamide | 909 (85%) |
| Chemistry: other | 231 (21%) |
| Chemistry: polyvinyl alcohol | 48 (4%) |
| Chemistry: MOF | 30 (3%) |
| Chemistry: graphene oxide | 22 (2%) |
| Chemistry: cellulose ester | 15 (1%) |
| Structure: polymeric TFC | 853 (79%) |
| Structure: TFN / hybrid | 186 (17%) |
| Structure: asymmetric | 17 (2%) |
| Structure: other / inorganic | 19 (2%) |
| Modification: synthesis additives | 265 (25%) |
| Modification: post-treatment, surface | 186 (17%) |
| Modification: synthesis monomers | 168 (16%) |
| Modification: synthesis solvent | 156 (15%) |
| Modification: no modification | 149 (14%) |
| Modification: other | 134 (12%) |
| Modification: synthesis support | 108 (10%) |
| Modification: deposition method | 37 (3%) |
| Filtration mode: cross-flow | 789 (73%) |
| Filtration mode: dead-end | 116 (11%) |
| Filtration mode: not recorded | 170 (16%) |
| CP derived, kf = 100 L m-2 h-1 | 956 (89%) |
| CP reported by the authors | 46 (4%) |
| CP not recorded | 73 (7%) |
| CP missing after quality control | 27 (3%) |
ENDTABLE

Indicators are multi-label, so rows do not sum to 1,075. Percentages are of 1,075 records.

### 2.2 Validation schemes

Two schemes are compared, and the comparison is the point of the paper. In the random scheme, records are split into five folds without regard to origin. In the grouped scheme, folds are built with GroupKFold on the reference identifier, so that every record of a given study falls in exactly one fold; a model is then always tested on studies it has never seen.

Hyper-parameters were tuned by an inner grid search on the training folds of each outer split, so that no information from the test fold reaches the model; early results that tuned on the full data were discarded. Three seeds (42, 7, 2024) were run for each configuration and metrics are reported on the pooled out-of-fold predictions. Four learners are compared: XGBoost [9], a random forest [10], ridge regression, and a median predictor. The last two are baselines in the strict sense; a model that does not beat the median predictor has no skill at all.

### 2.3 Attribution and uncertainty

SHAP values are computed with the exact TreeSHAP algorithm [11,12] through the booster's own prediction interface, so the numbers do not depend on a second implementation. For each record the SHAP values sum to the prediction minus the base value, and the attribution of a feature group is the sum of the mean absolute SHAP values over the features in that group, divided by the sum over all features.

Uncertainty is estimated by resampling studies, not records. One thousand bootstrap replicates were drawn at the level of the 187 references, all records of a drawn study entering together; the reported interval is the 2.5-97.5 percentile of the resulting share. A record-level bootstrap would be narrower and wrong, because records from the same study share an offset. Model-seed variability is reported separately, and the two are not combined.

Three perturbations probe how much the shares depend on analyst choices: removing CP from the feature set, restricting the corpus to records below 98% rejection, and deleting the largest single study one at a time (leave-one-reference-out, hyper-parameters held fixed at their full-data values so that the change reflects the data and not a re-tune).

## 3. Results and discussion

### 3.1 The corpus is a collection of studies, not a sample of membranes

Figure 1a shows the size distribution of the 187 studies. It is extremely skewed: the largest contributes 48 records (4.5% of the corpus), the median contributes 4, 48 studies contribute a single record, and ten studies account for 26% of all records. Figure 1c shows why the target cannot be treated as a continuous, well-sampled variable: the median rejection is 97.9%, the interquartile range is 94.6-99.2%, and 300 records (28%) sit above 99%. A histogram with 2-percentage-point bins piles half the corpus into its last bin.

FIG: fig1_corpus.png | Fig. 1. Structure of the corpus. (a) Records per study, ranked; the three largest studies contribute 48, 44 and 32 records. (b) Share of the total sum of squares that lies between studies for the three targets. (c) Distribution of observed rejection. The dashed line is the 98% cut that an NF-only convention would apply; it would discard 526 records. The 300 records above 99% are invisible to any criterion expressed with two digits. (d) Design space of pressure and salinity; colour is the number of records in each cell. The corpus is a set of discrete test conditions, not a covered plane.

Figure 1b decomposes the variance of each target into a between-study and a within-study part. Between studies lies 60.2% of the total sum of squares for rejection, 69.3% for log10 A and 67.9% for log10 B. The overall standard deviation of rejection is 12.3 percentage points, but the mean within-study standard deviation is 2.95 points: most of the spread that a model is asked to explain is the distance between laboratories, not the behaviour of a membrane. A study is not a nuisance parameter here; it is the largest single source of variation in the data.

The design space is equally lumpy (Fig. 1d, Fig. 5). There are 64 distinct pressures and 46 distinct salinities in 1,075 records, and 139 records sit at exactly 20 bar. Pressure above 70 bar is represented by 46 records, 45 of which exceed 100 bar, and 32 of those come from one patent. Any statement about the shape of a response curve at high pressure is therefore a statement about one or two laboratories.

### 3.2 Random folds measure study identity

Table 2 and Fig. 2a give the central result. Under random five-fold cross-validation, XGBoost reaches R² = 0.46 (RMSE 9.1 points) and the random forest 0.50 (8.7 points). Under study-grouped folds the same features, the same learners and the same tuning procedure give R² = 0.02 (12.2 points) and 0.12 (11.6 points). The ridge and median baselines are negative under both schemes, as they must be, but the gap between the two schemes for the tree models is 0.35-0.44 in R².

TABLE: Table 2. Out-of-fold performance for rejection (n = 1,075).
| Model | Random 5-fold R² | RMSE | Study-grouped 5-fold R² | RMSE |
| --- | --- | --- | --- | --- |
| XGBoost | 0.46 ± 0.03 | 9.1 | 0.02 ± 0.01 | 12.2 |
| Random forest | 0.50 ± 0.02 | 8.7 | 0.12 ± 0.00 | 11.6 |
| Ridge | 0.34 ± 0.01 | 10.0 | -0.12 ± 0.00 | 13.0 |
| Median baseline | -0.13 ± 0.00 | 13.1 | -0.14 ± 0.00 | 13.1 |
ENDTABLE

Mean ± standard deviation over three seeds; RMSE in percentage points of rejection. Hyper-parameters were tuned by an inner grid search on the training folds only.

The mechanism is visible in the errors rather than in the aggregate. The grouped model's out-of-fold error is concentrated in the tail that matters: for the 20 records below 50% rejection the mean absolute error is 59 points, and for the 155 records between 50 and 90% it is 17 points, against 2.1 points for the 481 records between 95 and 99%. The model has learned that most membranes reject well; it has not learned which ones fail.

Two choices that are each defensible in isolation reproduce the magnitude that is usually quoted for this kind of model. If the corpus is truncated at 98% rejection and evaluated with random folds, XGBoost returns R² = 0.49 and the random forest 0.54; the same truncated corpus under grouped folds returns -0.12 and -0.11. Neither choice is malicious, and together they turn a model with no transferable skill into one that looks publishable. The truncation removes the low-rejection records that carry the variance, and the random split lets a study's fingerprints appear on both sides of the split.

FIG: fig2_validation.png | Fig. 2. Validation scheme dominates the reported accuracy. (a) Pooled out-of-fold R² for rejection under random and study-grouped five-fold cross-validation, four learners. (b) The same feature set and learner predicting three targets: random folds inflate all three, and the grouped scores separate the targets only weakly.

### 3.3 The CP feature is an algebraic re-encoding of water flux

For 956 of 1,075 records (89%) the concentration-polarisation factor was not measured. It was computed from the film model as CP = exp(Jw/kf), with the mass-transfer coefficient kf fixed at 100 L m-2 h-1 for every record. This is stated in the database and is a reasonable default when kf is unknown. Its consequence for interpretability has not been drawn.

The film model behind that calculation is standard [8]. If CP = exp(Jw/kf), then Jw = kf ln(CP), and since the water flux obeys Jw = A (ΔP − Δπ), the water permeability follows as A = kf ln(CP)/(ΔP − Δπ). A model that sees CP, pressure and salinity can therefore recover A by arithmetic, without knowing anything about the membrane. Table 5 and Figure 3a test how exact this is on the records flagged as derived: the identity reproduces the reported permeability with r = 0.92 in log space, a slope of 0.98 and a median error of 2.2%, and on its own it explains 78% of the variance of log10 A. The value of kf implied by inverting the identity, A ΔP / ln(CP), has a median of 104 with an interquartile range of 101-121 (Fig. 3b), which is the assumed 100 recovered from the data.

TABLE: Table 5. Diagnostics of the concentration-polarisation feature.
| Diagnostic | Result | Consequence |
| --- | --- | --- |
| CP derived as exp(Jw/kf), one assumed kf | 89% of records | CP re-encodes water flux; it is not an independent variable |
| A rebuilt as kf ln(CP)/(ΔP − Δπ) | r = 0.92, median error 2.2% | a three-number identity replaces the measurement |
| kf implied by A ΔP / ln(CP) | median 104 [101-121] | the assumed value is recovered, confirming the construction |
ENDTABLE

Computed on records flagged as derived; Δπ is the van 't Hoff osmotic pressure of the feed at 298 K with i = 2. The identity uses no membrane property.

FIG: fig3_identity.png | Fig. 3. CP carries the flux, not the membrane. (a) Reported water permeability against the value rebuilt from CP, pressure and salinity by the film-model identity; the dashed line is parity. (b) Distribution of the kf implied by inverting the identity, centred on the assumed 100 L m-2 h-1. (c) Grouped R² for the three targets with the full feature set and with membrane descriptors only; the skill that survives is the part carried by CP and the operating variables.

The practical consequence is that CP cannot appear as an explanatory variable for a flux-linked target. In the rejection model it is the third largest contributor, and in a model of water permeability it is the first: CP takes 46% of the mean absolute SHAP value for log10 A, ahead of pressure (13%) and of every chemistry label (7% in total). That ordering is arithmetic, not physics. It also explains a counter-intuitive statistic: CP and A are essentially uncorrelated in rank (Spearman -0.03) although the identity recovers A from CP with r = 0.92, because pressure enters the identity as well. CP is a mixture of a material property and an operating variable, which is precisely the mixture the analysis was supposed to separate.

### 3.4 With CP removed, nothing transfers

Removing CP from the feature set and retraining under grouped folds leaves R² = -0.09 for rejection, -0.07 for log10 A and -0.08 for log10 B (Table 3, Fig. 3c). Membrane descriptors alone, that is the 19 chemistry, structure and modification indicators, carry no signal that survives a change of study. Under random folds the same descriptors give 0.41, 0.29 and 0.37, so the apparent content of the labels is almost entirely between-study contrast: polyamide membranes from one laboratory outperform PVA membranes from another, and a model that has seen both can exploit the difference without learning anything about polyamide.

TABLE: Table 3. Predictability as a function of the validation scheme and of the feature set.
| Target | Feature set | Random 5-fold R² | Grouped 5-fold R² |
| --- | --- | --- | --- |
| Robs (%) | all 29 features | 0.48 | 0.02 |
| | membrane descriptors + recording | 0.41 | -0.09 |
| | recording metadata only | 0.03 | -0.10 |
| log10 A | all 29 features | 0.84 | 0.57 |
| | membrane descriptors + recording | 0.29 | -0.07 |
| | recording metadata only | 0.00 | -0.10 |
| log10 B | all 29 features | 0.63 | 0.11 |
| | membrane descriptors + recording | 0.37 | -0.08 |
| | recording metadata only | 0.02 | -0.18 |
ENDTABLE

XGBoost with fixed hyper-parameters, mean of three seeds. Grouping is by reference, so no study contributes to both training and test folds.

This is not an argument that membrane chemistry does not matter. It is an argument that these descriptors, recorded as they are, do not carry transferable information about it. A chemistry label records the family of the selective layer; it does not record the cross-link density, the free volume, the charge or the defect population, which is what sets the salt permeability of a real film [7]. The corpus's inability to predict log10 B across studies (R² = 0.11 with everything, -0.08 with descriptors) is the sharpest statement of the gap: rejection is controlled by the same defects that the labels do not describe.

### 3.5 The chemistry/operation split is not identifiable

Table 4 gives the attribution shares for the full rejection model, with intervals from a study-level bootstrap. Operation takes 32.1% [23.2-39.5], chemistry 33.9% [24.0-47.1], modification 14.7% [11.6-18.1], polarisation 15.6% [13.0-18.8], structure 1.2% and recording metadata 2.5%.

TABLE: Table 4. Attribution shares for the rejection model, with uncertainty.
| Feature group | Share of mean abs(SHAP) (%) | 95% CI (study bootstrap) | s.d. over seeds (pp) | Loss of R² when permuted |
| --- | --- | --- | --- | --- | --- |
| Operation | 32.1 | 23.2-39.5 | 1.1 | 0.81 |
| Polarisation (CP) | 15.6 | 13.0-18.8 | 0.5 | 0.57 |
| Chemistry | 33.9 | 24.0-47.1 | 0.4 | 0.72 |
| Structure | 1.2 | 1.0-1.6 | 0.2 | 0.00 |
| Modification | 14.7 | 11.6-18.1 | 0.4 | 0.12 |
| Recording metadata | 2.5 | 1.8-3.2 | 0.1 | 0.00 |
ENDTABLE

The interval resamples the 187 references, not the 1,075 records. The last column is the in-sample loss of fit when the whole group is permuted jointly, averaged over 20 draws.

Three observations follow. First, the honest answer to the question in the title is "comparable": summing the groups gives 47.7% for the operating side (operation plus polarisation) and 49.8% for the material side (chemistry, structure, modification), and the intervals overlap across almost their whole range. Reporting a single number such as 49/51 without an interval would overstate the precision by an order of magnitude. Second, the split is not a decomposition of physics, because the two sides are not independent: CP is built from the flux, which is built from A and the pressure, so part of the "operating" share is material information in disguise, and the true partition of the attribution between them is not defined. Third, the split is not stable. Deleting the largest study, 48 records from a 1993 paper on polyvinyl alcohol sublayers, moves chemistry from 33.9% to 9.4% and operation from 32.1% to 46.2% (Fig. 6); the PVA indicator loses its support, and with it a third of the chemistry share.

FIG: fig6_nonidentifiable.png | Fig. 6. The split is not identifiable. Attribution shares for the rejection model under four analyses: the full corpus, CP removed, the corpus truncated at 98% rejection, and the corpus with its largest study (48 records) deleted. The chemistry share falls from 34% to 9% when one study is removed.

FIG: fig4_shap_summary.png | Fig. 4. SHAP summary for the rejection model, thirteen largest contributors. Each point is a record; colour is the feature value. The ranking is dominated by pressure, by a single chemistry label that is supported by one study, and by CP, which is derived from the flux.

The permutation column in Table 4 tells a related story from a different angle. Permuting the operation group destroys 0.81 of the in-sample R² and the chemistry group 0.72, but the chemistry share of mean absolute SHAP is no larger than the operation share. A group can be important to the fit and small in attribution, or the reverse, because SHAP measures average local influence while permutation measures the loss of a fitted function. Reporting one without the other invites the reader to over-interpret.

### 3.6 Dependence plots describe a grid, not a mechanism

Figure 5 shows the SHAP dependence of rejection on pressure, CP and salinity, with the marginal distribution of each variable below the panel. The patterns are steps rather than curves: the model's response is flat between 20 and 70 bar, drops at 100 bar, and jumps at the handful of salinities that the corpus actually contains. The apparent thresholds at 20 bar and near 0.03 M are not physical transitions; they are the locations of the largest piles in the histograms, where the model interpolates between adjacent clusters. Any claimed threshold that coincides with a spike in the design grid should be treated as an artefact until a study with intermediate conditions contradicts it.

FIG: fig5_dependence.png | Fig. 5. Dependence plots on a discrete design space. SHAP value for rejection against pressure (a), CP (b) and salinity (c); colour marks polyamide (a, b) or dead-end filtration (c). The histograms below each panel give the marginal distribution of the feature. Steps in the upper panels coincide with spikes in the lower ones, which is the signature of a grid rather than a mechanism.

This is also where the earlier reading of the corpus went furthest astray. A saturation threshold at CP = 1.5, an optimum at 20-30 bar and a step at 0.1 M salinity are all consistent with Figure 5 if one reads the point cloud as a curve. They are equally consistent with the histogram: the corpus has 139 records at exactly 20 bar, five salinities account for 68% of the records, and above 70 bar there are 46 records, 32 of them from a single patent. The dependence plot is a faithful picture of where the data are, not of how membranes behave.

## 4. Discussion

### 4.1 What a pooled database can support

Three uses are safe. First, within-study comparisons: if a paper reports a series of membranes tested under one protocol, the ordering within that series is meaningful, and a model that includes a study offset can learn from it. Second, study-level meta-analysis: the corpus can be used to ask whether, across laboratories, one class of membrane tends to reject better than another, provided the unit of analysis is the study and the uncertainty is computed at that level. Third, hypothesis generation about which descriptors are worth recording, which is what a null result is for.

Two uses are not safe. Cross-study prediction of rejection is not supported by these features, because the between-study variance dominates and the descriptors do not explain it. And mechanistic interpretation of pooled attributions is not supported at all, because the attribution mixes material, operating and recording information that the corpus cannot separate.

### 4.2 A reporting standard

The failures above are cheap to avoid. We propose seven items, each of which we would apply to our own work.

Group the folds by study, and say so in the methods. Report the number of studies, the number of records, and the share contributed by the largest study. Never truncate the target without stating the cut and showing the analysis without it. Treat derived quantities as derived: if a feature is computed from other features or from the target's ingredients, either exclude it or model the derivation explicitly. Report an interval that resamples studies, not records. Show the design grid next to any dependence plot, because a step in a SHAP curve is only meaningful if the data are dense where the step occurs. And always report a median baseline: a model that does not beat it has no skill, whatever its R².

The database side has a matching requirement. A field that says how a number was obtained is more valuable than the number itself, and the OMD already stores that information for CP. Extending the same discipline to rejection, pressure and salinity, and recording the protocol version, would let users filter on provenance rather than guess at it.

### 4.3 Limitations

The corpus is one database, and our conclusions are about it. A different corpus with richer descriptors, for instance cross-link density, free volume or defect density measured on the same films, might support cross-study prediction, and nothing here says otherwise. We compare one learner family in depth and three others for calibration; a neural network with study embeddings might extract more, although the grouped estimate is so far below zero that the headroom is in the features, not the model. Rejection is a noisy and protocol-dependent measurement, and part of the within-study variance we attribute to noise may be real chemistry that the labels do not capture. Finally, SHAP values are conditional on the fitted model and on the feature set; we report them for one model and perturb the feature set, which is the honest scope of the claim.

## 5. Conclusions

The OMD contains 1,075 records from 187 studies, and 60-69% of the variance of every performance metric lies between studies. A model evaluated on random folds reports R² = 0.46 for rejection; evaluated on studies it has not seen, it reports 0.02. For 89% of records the concentration-polarisation factor is exp(Jw/100), an algebraic function of the water flux, and the same identity rebuilds water permeability from CP, pressure and salinity with a median error of 2.2%. With CP removed, no target is predictable across studies. The attribution of rejection to operating conditions and to membrane chemistry is therefore comparable (48% against 50%) but not identifiable: the intervals span 16 to 23 percentage points, the two sides are not independent, and one 48-record study moves the chemistry share from 34% to 9%.

None of this says that membrane chemistry is unimportant. It says that a pooled corpus of published measurements, described by family-level labels, cannot be asked to weigh chemistry against operation, and that a SHAP value computed on such a corpus describes the corpus. The fix is procedural rather than conceptual: group the folds, report the study-level interval, keep derived features out of the explanation, and show the design grid beside the dependence plot. Applied to the OMD, those four habits turn an over-confident attribution into a defensible one.

## CRediT authorship contribution statement

Zibo Qin: conceptualisation, data curation, formal analysis, methodology, software, visualisation, writing - original draft.

## Declaration of competing interest

The author declares no competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

The re-built corpus, the scripts that reproduce every number and figure in this paper, and the raw SHAP matrices are available at https://github.com/QZB-QQ/OMD-XGBoost-SHAP and archived at https://doi.org/10.5281/zenodo.23618722 (version 2.0.0, concept DOI, always resolves to the latest release).

## Acknowledgements

The author thanks the curators of the Open Membrane Database, whose provenance fields made this analysis possible.

## References

[1] Greenlee, L.F., Lawler, D.F., Freeman, B.D., Marrot, B., Moulin, P., 2009. Reverse osmosis desalination: water sources, technology, and today's challenges. Water Res. 43, 2317-2348.

[2] Elimelech, M., Phillip, W.A., 2011. The future of seawater desalination: energy, technology, and the environment. Science 333, 712-717.

[3] Werber, J.R., Osuji, C.O., Elimelech, M., 2016. Materials for next-generation desalination and water purification membranes. Nat. Rev. Mater. 1, 16018.

[4] Park, H.B., Kamcev, J., Robeson, L.M., Elimelech, M., Freeman, B.D., 2017. Maximizing the right stuff: the trade-off between membrane permeability and selectivity. Science 356, eaab0530.

[5] Sholl, D.S., Lively, R.P., 2016. Seven chemical separations to change the world. Nature 532, 435-437.

[6] Ritt, C.L., Stassin, T., Davenport, D.M., DuChanois, R.M., Nulens, I., Yang, Z., Ben-Zvi, A., Segev-Mark, N., Elimelech, M., Tang, C.Y., et al., 2022. The open membrane database: synthesis-structure-performance relationships of reverse osmosis membranes. J. Membr. Sci. 641, 119927.

[7] Freger, V., 2005. Kinetics of film formation by interfacial polycondensation. Langmuir 21, 1884-1894.

[8] Strathmann, H., Keilin, B., 1969. Control of concentration polarization in reverse osmosis desalination of water. Desalination 6, 179-201.

[9] Chen, T., Guestrin, C., 2016. XGBoost: a scalable tree boosting system, in: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. ACM, pp. 785-794.

[10] Breiman, L., 2001. Random forests. Mach. Learn. 45, 5-32.

[11] Lundberg, S.M., Lee, S.-I., 2017. A unified approach to interpreting model predictions, in: Advances in Neural Information Processing Systems 30. pp. 4765-4774.

[12] Lundberg, S.M., Erion, G., Chen, H., DeGrave, A., Prutkin, J.M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., Lee, S.-I., 2020. From local explanations to global understanding with explainable AI for trees. Nat. Mach. Intell. 2, 56-67.

[13] Rudin, C., 2019. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nat. Mach. Intell. 1, 206-215.

[14] Roberts, D.R., Bahn, V., Ciuti, S., Boyce, M.S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J.J., Schroder, B., Thuiller, W., et al., 2017. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913-929.

[15] Kaufman, S., Rosset, S., Perlich, C., Stitelman, O., 2012. Leakage in data mining: formulation, detection, and avoidance. ACM Trans. Knowl. Discov. Data 6, 1-21.

[16] Varma, S., Simon, R., 2006. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7, 91.

[17] Chahbi, A., Rochd, S., Ezaier, Y., Dari, H., Korchi, M., Moultif, R., Hader, A., Tarras, I., 2026. Predicting water and salt permeance of polymeric desalination membranes using interpretable machine learning. Euro-Mediterr. J. Environ. Integr. 11, doi:10.1007/s41207-026-01223-8.

[18] Chang, R., Guan, H., Cai, X., Hao, S., Zhang, H., Ji, Z., 2026. Optimizing water-salt separation performance and mechanistic analysis of TFNi nanofiltration membranes via explainable machine learning. Desalination 625, 119925.

[19] Zhang, Y., Han, B., Song, Q., Jin, S., Lu, Z., Lu, S., Zhang, X., Zhang, Y., 2025. Revealing key structural and operating parameters on salt/dye separation of loose nanofiltration membrane by ensemble machine learning. J. Membr. Sci. 732, 124274.

[20] Ignacz, G., Bader, L., Beke, A.K., Ghunaim, Y., Shastry, T., Vovusha, H., Carbone, M.R., Ghanem, B., 2025. Machine learning for the advancement of membrane science and technology: a critical review. J. Membr. Sci. 713, 123256.
