# Synthetic single-cell data on OneK1K: privacy-utility benchmark (CAMDA 2026 ELSA)

> Giledereli B., Temiz B., Sattarzadeh Khanehbargh A. (Bogazici University). *Benchmarking Recent Single-Cell Synthetic Data Generation Methods on the OneK1K Dataset*. arXiv 2610.31454v1 [q-bio.GN] (2026-10-22; CC BY 4.0). [arXiv](https://arxiv.org/abs/2610.31454) · Code: none stated in the text

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. I read the full text (short, 5 pages, challenge write-up).

- **Roadmap phase(s)**: Cross-cutting (privacy/trust); [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) (clinical data sharing)
- **Status**: read (short challenge report, preprint)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: Compares scGFT (train-free Fourier), scLDM (latent diffusion) and Cell2Sentence for synthetic donor-linked scRNA-seq, scoring fidelity, downstream biology and membership inference (MIA). (paper)
- **Why it matters for the virtual cell**: Clinical-scale virtual cells need donor data; synthetic data is one route to sharing, but it must be audited for leakage beyond marginal similarity. (my take)
- **Main claim**: Handling of non-HVG genes is the dominant privacy lever: copying them from training cells gives MIA AUC 1.0, Poisson reconstruction brings it near random (0.5). (paper)

## 2. Problem it solves

CAMDA 2026 ELSA Health Privacy Challenge: generate synthetic cells from donor-split OneK1K (633,711 training cells from 490 donors; 634,022 test cells from 491 donors; 25,834 genes) that keep biology but resist MIA. (paper)

## 3. Method

Generative modeling restricted to highly variable genes (1,000 HVGs for scLDM) for compute reasons; non-HVG genes either copied from training cells or sampled from Poisson with training means. scGFT varies number of perturbed Fourier components (10 vs 25). Cell2Sentence used off the shelf (not fine-tuned), 200 genes per cell, 1% of data. Independent Poisson baseline. (paper)

## 4. Data

OneK1K only (see above). Not yet in [datasets](../03-data/datasets.md); candidate entry.

## 5. Evaluation and results

- MIA AUC-ROC: Poisson baseline 0.525; scGFT n=10 Poisson-nonHVG 0.739; scGFT n=25 Poisson 0.494; scGFT n=25 copied 1.000; scLDM HVG-only 0.530; scLDM + Poisson fill 0.500. (paper, Table 3)
- Fidelity: Poisson baseline is strong on marginals (Spearman 0.998). Joint structure: GT-vs-combined clustering ARI 0.220 for Poisson vs 0.342 scGFT (n=25) and 0.462 / 0.423 scLDM variants. (paper)
- Metrics are not correlated with each other; scLDM's near-zero Real-vs-Syn ARI is a cell-ordering artifact. (paper)
- Baseline: independent Poisson is a strong marginal baseline, as it should be.

## 6. Critical analysis

- Limitations (paper): HVG-restricted modeling due to compute; OneK1K sparsity and long tail of rare genes make metrics filter-sensitive; calls for donor-level privacy diagnostics rather than aggregate metrics.
- Weaknesses I see (my take): MIA AUC from small evaluation sets (accuracy values like 0.54, 0.51 suggest a few hundred samples, but the size is not stated in what I read); no confidence intervals; one dataset, one attack type; "near random" does not prove privacy against stronger attacks (e.g. donor-level or genotype linkage, cf. [sc-count-matrix-privacy-leakage](sc-count-matrix-privacy-leakage.md)); the copied-non-HVG result is somewhat expected.
- What would change my mind: a stronger attack (donor re-identification via eQTL/genotype) succeeding on the "random-AUC" configurations.

## 7. Relevance to my research

- Relation (my take): gives a concrete, cheap leakage audit recipe for any synthetic or generated-cell release in my pipeline.
- Hypotheses worth testing:
  1. On OneK1K (public), run the same MIA with bootstrapped CIs across 5 seeds; falsifiable: AUC 0.494 for scGFT n=25 has a CI that includes 0.5 and excludes 0.6.
  2. Apply the non-HVG-copy test to a perturbation generator: copy unperturbed control genes vs resample; falsifiable: MIA AUC is again near 1.0 for copying.
  3. Donor-level attack: link synthetic cells to donors via sex/XIST and HLA-expression signatures; falsifiable: donor-linking accuracy is above chance even when cell-level MIA is about 0.5.

## 8. Related work

[sc-count-matrix-privacy-leakage](sc-count-matrix-privacy-leakage.md); [fedscgen](fedscgen.md); [cell2sentence](cell2sentence.md); scGFT, scLDM (cited by the paper).

## Resources

- https://arxiv.org/abs/2610.31454
