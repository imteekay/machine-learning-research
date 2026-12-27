# E1.2: Does data curation matter more than data size?

- **Roadmap phase**: [Phase 1](../../../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling) · Hypothesis ladder rung: 1
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: a smaller, uniform corpus (one chemistry, 10x 3' v3, with uniform QC) matches or beats a corpus 4× larger that mixes chemistries without QC, for coarse cell-type annotation on unseen donors. *Null*: the larger heterogeneous corpus wins (more data always wins).

## Why it moves the research forward

It decides where pretraining effort goes (curation vs scale) and previews the scaling debate of Phase 2. If H holds, the Master's pipeline spends effort on uniform processing and QC. If not, it spends it on collecting more diverse data and relies on the model for robustness.

## Knowledge tested

- *Domain*: technical variation between chemistries (3' v2/v3, 5'), QC (low-depth and high-gene-count cells), why a model trained on one chemistry can fail on another.
- *Technical*: learning curves over corpus size, donor-level splits, controlled ablations, bootstrap over donors.

## Design

- **Data**: CELLxGENE Census 2025-11-08, human blood, primary data, normal donors, suspension cells. Labels: 7 coarse classes from the Cell Ontology term (CD4 T, CD8 T, other T [MAIT, γδ], NK, B, monocyte, DC). Ambiguous labels (generic "T cell", progenitors) dropped.
- **Honest limitation**: Census holds author-processed counts, so we cannot reprocess from reads as scBaseCount does. "Uniform" here means chemistry-uniform and uniform QC and normalization (CP10k, log1p), on a fixed 5,000-gene panel.
- **Splits**: donors (dataset + donor id) are split 80/20 *before* any sampling. Test pool: up to 300 cells per test donor, mixed chemistries (T_all), with the 10x 3' v3 part reported as T_v3.
- **Corpora** (train donors only, at most 300 cells per donor, at most 25% of a corpus from one dataset): A_het (all chemistries, no QC), B_uniform (10x 3' v3 only, QC: ≥ 500 genes, 1,000 ≤ counts), A_qc (A_het + same QC, separates chemistry from QC). Sizes n = 2k, 8k, 32k for all, plus A_het at 64k (= 2× the largest B; 4× for n = 16k is handled by 8k vs 32k).
- **Models**: HVG(2,000) + PCA(50) + logistic regression; the same PCA + a small MLP. HVG and PCA are fit on the training corpus only. 3 corpus seeds.
- **Code**: package `curation_mini`.

## Metric and success criterion (set before running)

Macro-F1 on T_all. H holds if, for n = 8k, B_uniform(n) ≥ A_het(4n = 32k) − 0.01 (mean over seeds and both models) **and** B_uniform(n) ≥ A_het(n). Also reported: gap with bootstrap 95% CI over test donors, the per-assay breakdown, and the learning curves. Pre-registered expectation: B wins on T_v3 but may lose on T_all because it never saw other chemistries; that outcome is a *rejection* of H on T_all.

## Results

Pools: 64k A + 45k extra-v3 train cells (donor-disjoint from the 30k test cells; test = 20% of donors). A_het spans 17 assay labels and 58 datasets, B_uniform one chemistry and 19 datasets. QC pass rate 84%. Mean macro-F1 over 3 seeds (`results/summary.csv`, `learning_curves.csv`, `criterion.json`):

| Corpus (n) | LR T_all | MLP T_all | LR T_v3 | MLP T_v3 | LR T_non-v3 |
|---|---|---|---|---|---|
| A_het 2k | 0.795 | 0.775 | 0.802 | 0.779 | 0.788 |
| A_het 8k | 0.853 | 0.863 | 0.871 | 0.884 | 0.845 |
| A_het 32k | 0.868 | 0.886 | 0.883 | 0.899 | 0.861 |
| A_het 64k | 0.872 | 0.890 | 0.889 | 0.906 | 0.864 |
| A_qc 8k / 32k | 0.855 / 0.868 | 0.867 / 0.884 | 0.875 / 0.888 | 0.885 / 0.894 | 0.845 / 0.856 |
| B_uniform 2k | 0.779 | 0.781 | 0.819 | 0.826 | 0.762 |
| B_uniform 8k | 0.837 | 0.846 | **0.887** | **0.891** | 0.819 |
| B_uniform 32k | 0.831 | 0.837 | 0.874 | 0.881 | 0.814 |

- **Pre-registered criterion** (T_all): B(8k) − A(32k) = −0.031 (LR) and −0.041 (MLP), required ≥ −0.01. Donor bootstrap 95% CI (seed 0): [−0.047, −0.018] LR, [−0.061, −0.044] MLP. B(8k) − A(8k) = −0.016 / −0.018, required ≥ 0. **H fails.**
- On T_v3 (same chemistry as B), B(8k) matches or beats A(8k): 0.887 vs 0.871 (LR), 0.891 vs 0.884 (MLP), and equals A(32k) in LR (0.887 vs 0.883). Pre-registered expectation confirmed.
- B stops improving at 8k (0.837 → 0.831 at 32k) while A keeps rising until 32k and flattens (0.868 → 0.872 at 64k).
- QC (A_qc vs A_het) is within ±0.01 at every n ≥ 8k and helps +0.01 at 2k.
- Deviation: B_uniform at 32k has fewer than 32k unique QC-passing v3 cells in some seeds; the actual n is in `learning_curves.csv`.

## Conclusion

- **Verdict**: H rejected on the pre-registered metric (T_all); supported only within the matched chemistry (T_v3).
- **What I learned**: for annotation on unseen donors, uniform data buys a better model *for that chemistry* at small n, but diversity buys robustness: the mixed corpus is better on other chemistries (+0.03 on non-v3 at 8k) and never loses on v3 at 32k. Size has diminishing returns past ~8–32k cells for coarse labels (7 classes, PCA + linear). QC on top of the same mix adds almost nothing at this scale.
- **Caveats**: B also has fewer datasets (19 vs 58), so chemistry uniformity and dataset diversity are confounded; "uniform" is not reprocessing from reads (scBaseCount), only chemistry + QC + normalization; coarse 7-class labels; labels are author-provided and differ by dataset; per-donor and per-dataset caps shape both corpora.
- **Progress signal met?** Yes, partly: data policy for the Master's pipeline is "keep mixed chemistries but record chemistry/dataset as covariates, filter by QC cheaply, do not buy size past the plateau", to be re-tested on fine-grained labels and with a batch-aware model.
- **Next step**: E2.2 (how much a pretrained backbone helps in the low-label regime); a follow-up could vary dataset count at fixed chemistry.
