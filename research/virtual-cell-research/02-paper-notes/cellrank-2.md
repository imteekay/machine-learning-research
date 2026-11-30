# CellRank 2: unified fate mapping in multiview single-cell data

> Weiler P., Lange M., Klein M., Pe'er D., Theis F. J. *CellRank 2: unified fate mapping in multiview single-cell data*. Nature Methods 21(7):1196–1205 (2024). DOI: 10.1038/s41592-024-02303-9 · PMC11239496 · bioRxiv 10.1101/2023.07.19.549685

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Source: PMC full text, first ~100k of ~164k characters. Repo not opened.

- **Roadmap phase(s)**: [Phase 0](../00-plan/roadmap.md#phase-0-foundations), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (main text; Methods partly)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: A Markov-chain framework: kernels build a cell-cell transition matrix from any data view (RNA velocity, pseudotime, CytoTRACE, real-time optimal transport, metabolic labeling); estimators (GPCCA) find initial, intermediate and terminal states, fate probabilities and driver genes. (paper)
- **Why it matters for the virtual cell**: Cell-state dynamics are the "time" axis a virtual cell must reproduce; it tells you which dynamics assumptions (velocity vs time-course OT) actually hold. (my take)
- **Main claim**: Velocity-only kernels fail where velocity assumptions are violated; kernels using pseudotime or real time points recover terminal states better, and fate probabilities run about 30x faster than CellRank 1. (paper)

## 2. Problem it solves

(paper) Fate mapping was tied to RNA velocity; multiview data (time points, metabolic labeling, ATAC) needs a modality-agnostic framework that scales to millions of cells.

## 3. Method

(paper) Kernels: Velocity, Pseudotime (soft threshold default b=10, nu=0.5), CytoTRACE, RealTime (WOT transport maps plus within-time similarity), metabolic-labeling vector field. Kernels combine by global weighted sum. Estimators: GPCCA macrostates; terminal state identification score (TSI); cross-boundary correctness (CBC); driver genes by correlating fate probabilities with expression. Metabolic labeling model r' = alpha - gamma*r, least squares over neighbourhoods.

## 4. Data

(paper) Human hematopoiesis 24,440 PBMCs; embryoid bodies 31,029 cells; pharyngeal endoderm 55,044 cells; MEF reprogramming 165,892 cells over 36 time points; C. elegans 22,370 cells; mouse organogenesis 1.3 million cells (scalability); intestinal organoids scEU-seq.

## 5. Evaluation and results

(paper) Hematopoiesis TSI: PseudotimeKernel 0.9 vs VelocityKernel 0.81. Pharyngeal endoderm: RealTimeKernel 0.92 vs Velocity 0.46 (10 of 11 terminal states). MEF reprogramming: 1 vs 0.79. Organoids: TSI 0.81 vs CellRank 1 at 0.71; cell-type purity 85% vs 67%. Fate probabilities about 30x faster; CytoTRACE ran on 1.3 million cells in under 2 minutes. Baselines are other CellRank kernels and CellRank 1, with limited external methods (dynamo compared on organoids only).

## 6. Critical analysis

- Limitations (paper): driver ranking is correlational, not causal; kernels disagree when assumptions break; projected velocity streams are sensitive to gene set and embedding; global kernel weights only; RealTime assumes closely spaced time points.
- Weaknesses I see (my take): "terminal state" truth is annotation-defined, so TSI partly rewards matching annotations; no perturbation held-out test of fate predictions.
- What would change my mind: fate probabilities predicting the shift in terminal-state composition after a real perturbation (e.g. a lineage-tracing or KO dataset).

## 7. Relevance to my research

- Dynamics are an underused test for virtual cells; fate probabilities give a quantity beyond expression that a model should preserve.
- Mini-experiments:
  1. On Paul15 or public hematopoiesis, compare Velocity vs Pseudotime kernel TSI, then test whether a scFM embedding as the connectivity space changes TSI. Falsifiable: scFM embedding TSI does not exceed a PCA embedding.
  2. Use CellRank driver genes on hematopoiesis and check overlap with CellOracle in silico KO ranking ([CellOracle](celloracle.md)). Falsifiable: top-30 overlap is not above that of random gene sets of matched expression.
  3. Apply the RealTimeKernel on MEF reprogramming, then ask whether a generative model's simulated trajectories preserve fate probabilities (rank correlation of terminal-state probabilities). Falsifiable: correlation below 0.5.

## 8. Related work

[CellOracle](celloracle.md); [SCENIC+](scenic-plus.md); [CIFM](cifm-generative-virtual-tissue.md); [flow matching review](flow-matching-bio-review.md); [CINEMA-OT](cinema-ot.md).

## Resources

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11239496 · Preprint: https://www.biorxiv.org/content/10.1101/2023.07.19.549685
- Code: not read; repo link was not in the text I fetched (cellrank package, check its docs).
