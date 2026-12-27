# E6.1: Do virtual-cell features add clinical value?

- **Roadmap phase**: [Phase 6](../../../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) · Hypothesis ladder rung: 6
- **Status**: done (H not supported; internal validation only, 19 patients)
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis (pre-registered, written before any model was fit)

- **H**: patient-level features built from a pre-treatment tumour's immune cells (cell-state composition, and the mean Geneformer embedding of its cells) predict response to checkpoint blockade better than clinical covariates (therapy type) and better than established bulk signatures (IFN-γ 6-gene score, pseudobulk expression). *Null*: ΔAUROC of the feature set over the best baseline has a bootstrap CI over patients that includes 0.
- **Secondary (method)**: a cell-level random split of the same data reports a much higher AUROC than a patient-level split (pseudoreplication), so any claim must use patient-level splits.

## Why it moves the research forward

This is the bridge from research to healthcare. A positive result would support a translational paper; a null result shows what the single-cell representation is missing, or that the cohort is too small to say. Whatever the result, this run fixes the protocol (patient-level splits, nested tuning, pre-treatment samples only, baselines that clinicians already have) that every later clinical claim must pass.

## Knowledge tested

- *Domain*: response definitions in checkpoint blockade (the cohort's responder / non-responder call), why on-treatment (post) samples leak the outcome, therapy type as a confounder (anti-CTLA4, anti-PD1, combination), T-cell exhaustion vs memory-like TCF7+ states.
- *Technical*: patient-level repeated cross-validation, pseudoreplication, label-permutation null for a tiny cohort, paired bootstrap over patients for ΔAUROC, calibration slope.

## Design

- **Data**: Sade-Feldman et al. 2018, melanoma CD45+ cells, Smart-seq2 (GEO GSE120575). Only **pre-treatment** samples are used (their baseline tumours). Patient label = the cohort's responder / non-responder call; the one clinical covariate is therapy at the pre-treatment sample.
- **Feature sets** (all computed per patient, with any cell-clustering fitted only on training patients inside each fold):
  1. clinical: therapy type
  2. bulk: IFN-γ 6-gene signature (IDO1, CXCL10, CXCL9, HLA-DRA, STAT1, IFNG) from the pseudobulk; and ridge-logistic on pseudobulk top-variance genes
  3. composition: fractions of cells in k-means cell states (k = 8, fitted on training cells)
  4. scFM: mean frozen Geneformer V1-10M embedding of the patient's cells (PCA-reduced inside the fold)
  5. combinations with the clinical covariate
- **Evaluation**: repeated stratified patient-level 5-fold CV (20 repeats), logistic regression with L2 (strength by inner CV), pooled out-of-fold AUROC with a bootstrap CI over patients, paired bootstrap of ΔAUROC against the clinical baseline and against the IFN-γ score, 500 label-permutation AUROCs as the null, calibration slope and Brier score.
- **No external cohort.** The second candidate cohort (Yost 2019 BCC, GSE123813) has no response labels in GEO and I did not reconstruct them from memory. So this is **internal validation only**: it cannot support a claim of generalisation to another hospital or tumour type. No survival endpoint exists in the cohort, so no C-index.

## Metric and success criterion (decided before running)

- H holds only if a feature set's out-of-fold AUROC beats both the clinical baseline and the IFN-γ score with a ΔAUROC CI excluding 0, and its AUROC lies above the 95th percentile of the permutation null.
- With about 20 patients, a CI excluding 0 requires a large effect; an inconclusive result is the expected outcome and will be reported as such.

## Results

19 pre-treatment patients (9 responders, 10 non-responders; 12 anti-PD1, 5 anti-CTLA4 + PD1, 2 anti-CTLA4), 5,928 CD45+ cells, 17,048 genes. Repeated (20×) stratified patient-level 5-fold CV; AUROC of the repeat-averaged out-of-fold prediction, bootstrap CI over patients, `results/e61.json`.

| Feature set | AUROC [95% CI] | permutation null (mean, 95th pct) | permutation p | calibration slope |
|---|---|---|---|---|
| clinical (therapy) | 0.38 [0.10, 0.68] | 0.44, 0.65 | 0.64 | -0.74 |
| IFN-γ 6-gene score | 0.77 [0.51, 0.96] | 0.43, 0.63 | 0.02 | 29.6 |
| bulk pseudobulk expression | 0.73 [0.46, 0.95] | 0.49, 0.78 | 0.10 | 2.0 |
| cell-state composition (k = 8) | 0.78 [0.49, 0.99] | 0.49, 0.76 | 0.06 | 4.2 |
| mean Geneformer embedding | 0.74 [0.49, 0.95] | 0.49, 0.73 | 0.06 | 1.7 |
| composition + clinical | 0.78 [0.44, 1.00] | 0.51, 0.75 | 0.05 | 3.1 |
| scFM + clinical | 0.74 [0.46, 0.97] | 0.52, 0.80 | 0.10 | 1.2 |

Paired bootstrap ΔAUROC (over patients):
- against the **clinical** baseline: composition +0.39 [+0.02, +0.74], composition + clinical +0.39 [+0.07, +0.73], scFM + clinical +0.36 [+0.03, +0.67]. These "wins" come from the baseline being *below* chance (0.38).
- against the **IFN-γ score**: composition +0.00 [-0.28, +0.28], scFM -0.03 [-0.28, +0.21], bulk expression -0.04 [-0.33, +0.21].

**Pseudoreplication.** Same features and model on single cells: a random cell-level split gives AUROC **0.89**; splitting by patient gives **0.64**. The cell-level number only shows that cells of the same patient resemble each other.

Deviations and limits: the pre-registered 500 permutations were reduced to 100 (cost; the p-value resolution is 0.01). There is no external cohort and no survival endpoint (see Design). With 19 patients one patient moves AUROC by about 0.05, and the permutation null's 95th percentile is 0.63 to 0.80, so almost any AUROC below 0.8 is compatible with chance.

## Conclusion

- **Verdict**: H not supported. No feature set beats the IFN-γ score (ΔAUROC about 0, CI ±0.3). Composition and scFM features beat therapy type, but therapy alone is below chance, so that is not evidence of value. Only the IFN-γ score passes the permutation test at 0.05 (p = 0.02), and its calibration slope of 29.6 shows over-confident, unusable probabilities.
- **What I learned**: (1) at about 20 patients, nothing beyond an established signature can be demonstrated; a CI excluding 0 needs an effect above 0.3 AUROC. (2) Cell-level splits inflate AUROC from 0.64 to 0.89 on the same data, so patient-level splits are mandatory. (3) Post-treatment samples must be excluded because they carry the outcome. (4) Learned representations (composition, Geneformer) reach the same AUROC as a six-gene signature, i.e. they are not worse but not better. (5) Honest calibration and decision-curve analysis need hundreds of patients.
- **Progress signal met?** Partly: the protocol is fixed and the model card line is clear (internal validation only, n = 19, no claim of added value), but the question is not answered.
- **Next step**: find a second cohort *with* response labels or survival (e.g. a larger melanoma or breast ICB single-cell cohort) for external validation; pool cohorts with patient-level splits; add spatial niche features (E5.x) once cohorts with outcomes exist.

## Learnings ledger

- *Biology*: in pre-treatment melanoma immune cells the IFN-γ (antigen presentation and chemokine) signature separates responders from non-responders as well as any learned feature set (AUROC 0.77); therapy type alone has no signal in this cohort. *New*.
- *Biology*: response to checkpoint blockade is read from the *pre-treatment* tumour; post-treatment samples reflect the response. *New (method)*.
- *ML*: cell-level random splits give AUROC 0.89 vs 0.64 for patient-level splits on identical features: pseudoreplication. *New*.
- *ML*: with 19 patients, the label-permutation 95th percentile is already 0.63 to 0.80; report it next to every AUROC. *New*.
- *ML*: a mean-Geneformer patient embedding gives no gain over a 6-gene signature at this sample size. *Confirms E2.1, E2.2 (embedding ≈ simple baseline)*.
