# Escape fraction: escaping cells dilute CRISPR screen responses unequally across cell types

> Xuanrui Huang (National University of Singapore). *Escaping cells dilute CRISPR screen responses unequally across cell types*. arXiv 2610.35508v1 [q-bio.QM] (2026-10-26, CC BY 4.0; preprint). [arXiv](https://arxiv.org/abs/2610.35508) · Code: https://github.com/xuanruihuang/which-cells-are-measured

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim. I read the full text; I did not open the repo (**(code)** claims are only the URLs the paper gives).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) (ground truth quality, cross-cell-type transfer, benchmark design)
- **Status**: read (single-author preprint, not peer reviewed)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: Defines the "escape fraction" of a perturbation: the share of measured cells carrying a guide whose target was not effectively knocked down. Estimates it by fitting target-gene counts per cell as a mixture of knocked-down and control-level cells. (paper)
- **Why it matters for the virtual cell**: Perturbation "ground truth" is an average over guide-carrying cells. If a fraction escaped, the label is shrunk toward no change, differently per cell type, and this contaminates cell-type comparisons, transfer-model training and benchmark scoring. (paper)
- **Main claim**: The response size (squared size of the reproducible expression change) falls to (1-e)^2 of the knocked-down-cell response. The escape fraction rises with gene essentiality and differs by cell type, reaching about half of measured cells in hESCs for the most essential genes. (paper)

## 2. Problem it solves

Three common uses of multi-cell-type screens all assume guide-carrying cells were knocked down: (1) biological claims of "resistance" (e.g. hESCs vs K562), (2) training cross-cell-type transfer models, (3) scoring them. Cells grow days to two weeks before sequencing; knocked-down cells of essential genes are depleted or arrest while escapers keep growing, so escapers increase in share. Earlier tools (Mixscape, ContrastiveVI+) treat escapers within a dataset; the cross-cell-type difference and its effect on the three uses had not been measured. (paper)

## 3. Method

- Fit own-target counts per cell as a two-component mixture (knocked down vs control level) to estimate e per perturbation. (paper)
- Validation by simulation: control cells thinned to 0.2 of control for a set fraction; fitted e within 0.013 of truth at the median for fractions 0.1-0.7; 90% of estimates within about +/-0.08 at 150 cells and +/-0.04 at 400 cells. Other genes of similar expression prefer two groups for only 1-4.5% of perturbations. (paper)
- Three outcomes after knockdown of essential genes are distinguished: depletion, arrest (more G1), tolerance. (paper)
- Response size compared on knocked-down cells or corrected by e; where cells arrest, the cell-cycle signature should be removed first. (paper)

## 4. Data

Published data only (paper): K562, RPE1, HepG2, Jurkat, hESC, iPSC, primary resting CD4+ T, astrocytes, 16 knockout lines, a K562 time course, and the X-Atlas/Orion HCT116 and HEK293T screens (Hugging Face Xaira-Therapeutics/X-Atlas-Orion), plus the Virtual Cell Challenge H1 hESC data. Analyses cover CRISPRi/knockout in dividing cultured cells only. No new data.

## 5. Evaluation and results

- Most essential genes: about half of measured cells escaped in hESCs, a third in K562 day 8 and in Jurkat, a fifth or less in RPE1, HepG2 and K562 day 6; 0.07-0.17 for non-essential genes. (paper)
- hESC vs K562: ratio of response 0.17 over all shared genes (reproducing prior "resistance" report); 1.07 (95% interval 0.84-1.30) on genes knocked down well in both; ratio near one where more than half of expected hESC cells remain, a few percent where fewer than 5% remain. (paper)
- Simplest transfer model (one scale coefficient, K562 -> hESC, most essential genes): coefficient 0.27 learned from all cells vs 0.45 from knocked-down cells, 1.65x smaller (95% interval 1.53-1.79). (paper)
- Benchmark effect: K562 responses as predictions for hESCs are asked to be shrunk to about 0.6 and are rated more than twice as bad as predicting no change; restricting ground truth to knocked-down cells removes most of the requested shrinkage and halves the error (still slightly above no-change). (paper)
- Baselines: only the simplest linear scale model tested; whether complex models learn the same was not tested. (paper)

## 6. Critical analysis

- Limitations (paper): dividing cultured cells, CRISPRi/knockout only (not activation, drug, in vivo, combinatorial); only simplest transfer model; each cell type from one study, so cell type is confounded with protocol (though differences persist across types sharing effector and library); replicates exist for only part of the data; no per-cell protein readout, so e is validated against simulation and measured dilution, not independent knockdown measurement; ambient RNA not modeled. The HEK293T vs HCT116 difference is not resolved (matching premise not met).
- Weaknesses I see (my take): single author, no peer review; the two-group mixture assumes knockdown is bimodal, though the paper tests graded knockdown (called two groups for 78-88% of genes). It cannot distinguish "remaining knocked-down hESCs resist" from "most responsive cells were eliminated". The paper itself proposes a direct test (prevent depletion) but does not run it.
- What would change my mind: an orthogonal protein-level per-cell knockdown measurement disagreeing with e; or whole-benchmark rescoring showing model rankings do not change when ground truth is restricted to knocked-down cells.

## 7. Relevance to my research

- Relation to hypotheses (my take): directly relevant to any claim that a virtual cell "regresses to the mean" or that a model is a poor predictor; part of "mean-baseline wins" may be diluted labels. Complements [systema](systema.md) (systematic variation) and [x-atlas-orion](x-atlas-orion.md) (a source dataset), [perturbench](perturbench.md).
- Hypotheses worth testing:
  1. On X-Atlas/Orion HCT116/HEK293T and the VCC H1 data, estimate e per perturbation; falsifiable prediction: the gap between a trained model and the mean baseline (per-perturbation MSE relative to no-change) shrinks monotonically as e decreases; if the gap is independent of e, dilution is not driving the baseline result.
  2. Re-rank two public models on the VCC H1 set using ground truth restricted to knocked-down cells vs all cells; falsifiable: model rank order is unchanged (Spearman > 0.95); if it changes, published rankings are partly a label-quality artifact.
  3. Add e (or per-perturbation cell count) as a covariate in a Replogle K562 vs RPE1 transfer regression; falsifiable: the learned cross-cell-type scale coefficient rises by about 1.5x or more when fit on knocked-down cells, as reported for hESC.

## 8. Related work

Mixscape, ContrastiveVI+ (escaper removal); [replogle-2022-genome-scale-perturb-seq](replogle-2022-genome-scale-perturb-seq.md); [systema](systema.md); [perturbench](perturbench.md); [x-atlas-orion](x-atlas-orion.md).

## Resources

- https://arxiv.org/abs/2610.35508
- https://github.com/xuanruihuang/which-cells-are-measured (code; release 1.0.0 archived at doi 10.5281/zenodo.23480448, per paper)
