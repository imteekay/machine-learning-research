# E3.4: Does ATAC predict RNA within a cell type on an unseen site?

- **Roadmap phase**: [Phase 3](../../../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context) · Hypothesis ladder rung: 3
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Driving paper notes**: [EpiAgent](../../../02-paper-notes/epiagent.md), [ChromBERT](../../../02-paper-notes/chrombert.md), [unified framework benchmark](../../../02-paper-notes/unified-framework-benchmark-scfms.md)

## Hypothesis

- **H**: on held-out sites and unseen donors, a ridge model from ATAC (gene-activity PCA-50) predicts the *within-cell-type* RNA residual (RNA minus the training cell-type mean) with a median per-gene Pearson ≥ 0.05, at least 0.05 above a feature-shuffled control and above direct gene-activity calibration. *Null*: ATAC predicts cell type only; within a type its signal is at the control level once a new site shifts the features.

## Why it moves the research forward

The Master's hypothesis is that chromatin context improves cell-state prediction. E4.1 and E3.3 found context does not help perturbation prediction in Perturb-Multiome. This asks the more basic question on the cleanest paired data: how much *state* information beyond cell type does ATAC carry for RNA across sites, which bounds what any chromatin-conditioned model (EpiAgent, ChromBERT-style) can add.

## Knowledge tested

- *Domain*: lineage priming and continuous differentiation states inside a cell type; ATAC sparsity; site-specific offsets in ATAC LSI (E3.2 found R² −0.18 for a global mean on an unseen site).
- *Technical*: residualising against training cell-type means, leave-one-site-out with unseen donors, per-site centering as an ablation, shuffled-feature control.

## Design

- **Data**: NeurIPS 2021 BMMC Multiome (GSE194122; reuses E3.2's cached matrices): 44,977 cells in the folds, 11,461 genes present in both RNA and the shipped ATAC gene-activity matrix, 22 cell types, 4 sites.
- **Targets**: log1p(1e4-normalised) RNA of the 1,000 highest-variance genes (chosen on training cells). Residual = value − training cell-type mean.
- **Features**: top-5,000 variance gene-activity genes → PCA-50, fit on training cells only.
- **Models**: cell-type mean (true labels; reference for total correlation); direct gene activity (per-gene linear calibration), total and within-type; ridge LSI → residual; ridge on per-site-centered LSI (transductive ablation); ridge on shuffled training features (control).
- **Splits**: leave-one-site-out, 12,000 training cells from the other three sites, ≤ 4,000 test cells from the held-out site's donors that appear in no other site (as in E3.2). 4 folds.
- **Pre-registration**: design fixed after a 4,000/1,500 `--quick` pilot with the same pipeline (within-type 0.029).

## Metric and success criterion

Median over the 1,000 genes of the Pearson correlation between predicted and true within-type residuals across test cells; mean over 4 folds. H holds if ridge_lsi_within ≥ 0.05 and exceeds shuffled by ≥ 0.05 and direct gene activity.

## Results

Mean over 4 held-out sites:

| Method | Median per-gene Pearson | Genes with r > 0.05 |
|---|---|---|
| cell-type mean (total, oracle labels) | 0.219 | 97% |
| ridge LSI + type mean (total) | 0.226 | 98% |
| direct gene activity (total) | 0.050 | 49% |
| **direct gene activity (within type)** | 0.023 | 19% |
| **ridge LSI (within type)** | 0.034 | 36% |
| ridge, site-centered LSI (within type) | 0.043 | 43% |
| shuffled features (within type) | −0.002 | 6% |

- Ridge − shuffled: +0.036, positive in 4/4 folds (+0.033 to +0.038). Ridge − direct gene activity: +0.011 (4/4 positive, range +0.004 to +0.015). Site-centered − ridge: +0.009 (4/4).
- Adding ATAC to the type mean raises total correlation by only 0.007 (0.226 vs 0.219).

## Conclusion

- **Verdict**: H rejected on the pre-registered threshold (0.034 < 0.05), though the direction is real: ATAC carries within-type RNA signal on unseen sites and donors (shuffled control at 0), but it is small.
- **What I learned**: (1) almost all of ATAC's predictive value for RNA is cell identity; within a type the median gene gets r = 0.034, and only 36% of genes exceed 0.05. (2) A learned linear map beats direct gene-activity calibration within type (+0.011) but not by much. (3) Aligning the site offset (per-site centering) adds +0.009, so the site shift is not the main limit. (4) For a chromatin-conditioned virtual cell the room above "cell type + noise" is thin, consistent with E4.1 and E3.3.
- **Caveats**: the RNA noise ceiling within type is unknown (sparse 10x data; a split-half ceiling would tell how much is reachable); gene-activity features are a coarse summary of ATAC (no peak-level or sequence model); linear ridge only; 1,000 HVGs; cell type taken from published labels.
- **Progress signal**: a within-type, leave-one-site-out ATAC→RNA benchmark with shuffled and direct-activity controls.
- **Next step**: add a noise ceiling (split metacells) and a peak-level nonlinear model (e.g. a small MLP on LSI of peaks) before concluding that chromatin has no further information.

## Learnings ledger

- Across unseen sites and donors, ATAC gene-activity PCA-50 predicts within-cell-type RNA residuals with median per-gene Pearson 0.034 (shuffled −0.002, direct gene activity 0.023); adding it to the cell-type mean raises total correlation only 0.219 → 0.226. (E3.4, *new*; consistent with E4.1 and E3.3)
- Per-site centering of ATAC LSI adds only +0.009 within type, so site offset is not the main limit of ATAC→RNA transfer. (E3.4, *new*; qualifies E3.2)
