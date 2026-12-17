# scIB-E: scIB extended to intra-cell-type biological conservation

> Yi C., Cheng J., Liu W., Liu J., Li Y. *Benchmarking deep learning methods for biologically conserved single-cell integration*. bioRxiv 2024.12.09.627450 (posted 2024-12-13, v1; a PubMed record, PMID 41267095, exists, so a journal version may be out, venue not verified). [PDF](https://www.biorxiv.org/content/10.1101/2024.12.09.627450v1.full.pdf) · DOI: 10.1101/2024.12.09.627450 · Code: not checked

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the v1 bioRxiv PDF (36 pages): abstract, Results, Discussion. I did not read the Methods formulas or supplementary tables; effect sizes are those quoted in the main text.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (v1 preprint main text; Methods/supplement skimmed or unread)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: 16 deep-learning integration methods built in one scVI/scANVI framework (varying batch-removal and cell-type-supervision losses), used to show that scIB under-measures within-cell-type structure, plus a fix: extra metrics (scIB-E) and a Corr-MSE loss.
- **Why it matters for the virtual cell**: disease and perturbation effects often live inside a cell type. A metric that rewards cell-type purity ignores exactly the signal the virtual cell must keep.
- **Main claim**: stronger cell-type regularization improves scIB bio-conservation and total score while eroding intra-cell-type variation, which scIB cannot see; adding PCR-comparison and Jaccard indices (scIB-E) and a Corr-MSE loss better preserves it. **(paper)**

## 2. Problem it solves

scIB's biological metrics depend on pre-annotated labels, so they cannot quantify unsupervised variation within a label (micro-populations, disease subtypes, developmental gradients); its batch metrics (iLISI, kBET, graph connectivity) look only at local neighbors. **(paper)**

## 3. Method

- Three levels: level 1 batch-label-only losses (GAN, HSIC, orthogonal projection, mutual-information minimization, reverse backprop RBP, reverse cross-entropy RCE) on scVI; level 2 cell-type-label losses (supervised contrastive CellSupcon, IRM, domain meta-learning) on scANVI; level 3 combinations plus domain class triplet loss. Hyperparameters via Ray Tune. **(paper)**
- Intra-cell-type diagnostics: a PCR-comparison index for cell variation (PCR comparison-cell, proportion of cellular variance preserved), a Jaccard index of kNN-graph edge preservation before vs after integration within each batch, and the existing PCR comparison-batch. scIB-E has three categories: batch correction, inter-cell-type conservation, intra-cell-type conservation. **(paper)**
- Corr-MSE loss: keeps within-batch correlation similarity between cells before and after integration. **(paper)**

## 4. Data

Immune cells, pancreas, NeurIPS 2021 BMMC (benchmarking); Human Lung Cell Atlas with five annotation levels (validation of the intra-type claim, training on level-1 labels); Human Fetal Lung Cell Atlas (developmental-stage ground truth; Moran's I and Geary's C for trajectory conservation). **(paper)** None new for [datasets](../03-data/datasets.md); the multi-level HLCA annotation is the useful resource.

## 5. Evaluation and results

- Raising CellSupcon strength (0, 10, 50, 100) increased every scIB bio-conservation index and the scIB total, while PCR comparison-batch fell steadily, which the authors read as loss of non-label biological variance. **(paper)**
- With level-1 labels for training, scIB indices evaluated at finer annotation levels vary, showing scIB does not capture within-label diversity. **(paper)**
- Corr-MSE on average: intra-cell-type conservation +6.61 ± 5.49%, batch correction -4.02 ± 1.84%, scIB-E total +1.43 ± 1.71%, no significant effect on inter-type conservation. **(paper)** Note the error bars: the total gain is within one SD.
- Fetal lung: scVI (no labels) has the highest intra-type score and better developmental-trajectory conservation; scANVI and domain class triplet loss, trained on broad labels, lose intra-type structure; Corr-MSE recovers some of it. Domain class triplet loss was the best level-3 design. **(paper)**
- Baselines: scVI and scANVI, strong and standard. No PCA/linear baseline appears in what I read.

## 6. Critical analysis

- Limitations (paper): improvements in preserving variation remain partial (discussion text truncated in my read; not fully verified).
- Weaknesses I see (my take): (a) "intra-cell-type" is proxied by finer labels or development stage not used in training, so it is label-based again at a finer level; (b) PCR-comparison and Jaccard indices reward staying close to the *input* data geometry, so an identity-like embedding (PCA) is favored, which may retain batch effects; the paper's own trade-off (-4% batch score) reflects this; (c) effect sizes for Corr-MSE are small relative to their variability; (d) preprint, v1; (e) conclusion that scIB total improves with label regularization is the same effect [drifting islands](./drifting-islands-embedding-metrics.md) exploit, here seen as a trade-off rather than a failure.
- What would change my mind: scIB-E rankings predicting held-out disease-state classification within a cell type better than scIB rankings.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: E1.1 (integration without erasing disease). scIB-E's intra-type category is the right metric family, and the PCR-comparison and Jaccard indices are cheap to add.
- Hypotheses worth testing (public data: HLCA core or a COVID/IFN PBMC dataset):
  - **H1**: as supervised-contrastive weight rises (0, 10, 50, 100), within-cell-type separability of disease vs healthy cells (AUROC of a logistic probe inside the cell type) falls monotonically, while scIB total rises. Null: probe AUROC is flat.
  - **H2**: the PCR comparison-batch index tracks the within-type disease AUROC (Spearman above 0.6) across the 16 methods. Null: no correlation, which would say PCR comparison is not a disease-signal proxy.
  - **H3**: PCA with no integration ranks first on intra-cell-type conservation in scIB-E on a single-donor-per-condition dataset. If so, the intra-type category rewards under-correction.

## 8. Related work

[Silhouette shortcomings](./silhouette-shortcomings.md), [drifting islands](./drifting-islands-embedding-metrics.md), [informed batch correction](./informed-batch-correction.md), [scPoli](./scpoli.md), [scvi-tools](./scvi-tools.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2024.12.09.627450v1 · PubMed: https://pubmed.ncbi.nlm.nih.gov/41267095/
