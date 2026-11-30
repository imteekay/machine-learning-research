# FateMap: diverse clonal fates emerge upon drug treatment of homogeneous cancer cells

> Goyal Y., et al. *Diverse clonal fates emerge upon drug treatment of homogeneous cancer cells*. Nature 620:651–659 (2023). DOI: 10.1038/s41586-023-06342-8 · Preprint (earlier title "Pre-determined diversity in resistant fates emerges from homogenous cells after anti-cancer drug treatment"): bioRxiv 10.1101/2021.12.08.471833

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. **Nature and bioRxiv full text were blocked (redirect/429); this note is abstract/search-snippet level only. No numbers, cell lines or drugs are asserted.** Full author list not captured.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: FateMap combines DNA barcoding with scRNA-seq to follow single-cell-derived clones through anti-cancer drug treatment. (paper)
- **Why it matters for the virtual cell**: It is a direct, designable test of whether drug response is predictable from the pre-treatment cell state, the core promise of a virtual cell for resistance. (my take)
- **Main claim**: Resistant clones from homogeneous cells take molecularly, morphologically and functionally distinct resistant types, largely predetermined by pre-existing molecular differences, not extrinsic factors; patient samples show evidence for these types. (paper)

## 2. Problem it solves

(paper) Whether resistance diversity arises from pre-existing cell-intrinsic variation or from stochastic or extrinsic events during treatment.

## 3. Method

(paper) DNA barcoding of cells before treatment, scRNA-seq to link barcodes to transcriptional state of resistant clones. Protocol details not read.

## 4. Data

Not read (full text unavailable). Check the paper's data availability statement.

## 5. Evaluation and results

(paper, abstract level) Distinct resistant fate types per starting population; pre-existing differences largely determine fate; clinical samples consistent. Baselines and quantitative results not read.

## 6. Critical analysis

- Limitations (paper): not read.
- Weaknesses I see (my take): a barcoded-clone design identifies heritable pre-existing states but cannot separate them from slowly decaying epigenetic memory; cell-line models may not transfer to in vivo tumors.
- What would change my mind: pre-treatment state failing to predict clone fate type in an independent cell line.

## 7. Relevance to my research

- Gives a "twin-experiment" style ground truth for cell-state-to-fate prediction, rarely used for scFM evaluation.
- Mini-experiments (after reading full text and obtaining the public data):
  1. Train a classifier from pre-treatment barcode-matched expression to resistant-fate type; compare scFM embedding vs PCA vs HVG. Falsifiable: the scFM does not beat PCA on held-out clones.
  2. Test whether sister clones (same barcode, split before treatment) share fate type above chance. Falsifiable: concordance not above permutation null.
  3. Run CellRank 2 ([CellRank 2](cellrank-2.md)) on pre-treatment data and check whether its fate probabilities rank the observed fates. Falsifiable: AUROC under 0.6.

## 8. Related work

[CellRank 2](cellrank-2.md); [scDrugMap](scdrugmap.md); [AI virtual cell for precision oncology](ai-virtual-cell-precision-oncology.md); [CellOracle](celloracle.md).

## Resources

- Publisher: https://www.nature.com/articles/s41586-023-06342-8 (blocked for fetch) · Preprint: https://www.biorxiv.org/content/10.1101/2021.12.08.471833
