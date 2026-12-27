# CellOracle: GRN inference from multiomics plus in silico TF perturbation

> Kamimoto K., Stringa B., Hoffmann C. M., Jindal K., Solnica-Krezel L., Morris S. A. *Dissecting cell identity via network inference and in silico gene perturbation*. Nature 614(7949):742–751 (2023). DOI: 10.1038/s41586-022-05688-9 · PMC9946838 · Code: https://github.com/morris-lab/CellOracle

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Source: PMC full text, first ~100k of ~229k characters (Methods tail not read). Repo not opened.

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (main text; Methods partly)
- **Read on**: 2026-12-01

## 1. TL;DR

- **What**: A mechanistic, linear GRN model. A scATAC-derived (or promoter-only) base GRN is pruned by cluster-wise regularized regression on scRNA-seq, then a TF's expression shift is propagated through the network to simulate knockout and the resulting cell-identity shift. (paper)
- **Why it matters for the virtual cell**: It is the classic "explicit mechanistic operator" baseline. It predicts perturbation effects using only unperturbed wild-type data, so it can be scored against Perturb-seq as a non-deep-learning competitor. (my take)
- **Main claim**: Simulated TF knockouts reproduce known phenotypes in haematopoiesis and zebrafish, and predicted a new *noto* loss phenotype (prechordal plate expansion) that was validated, and *lhx1a* as an axial mesoderm regulator. (paper)

## 2. Problem it solves

(paper) Deep-learning perturbation models are black boxes, and static GRN analysis does not capture dynamic cell identity. CellOracle gives interpretable, TF-level perturbation simulation from observational data.

## 3. Method

(paper) Four steps: (1) cluster-wise regularized linear regression builds state-specific GRNs; (2) the TF shift is propagated through the GRN (shifts, not absolute values); (3) transition probabilities of cell identity are estimated by comparing the simulated shift to neighbouring cells; (4) transitions become a 2D vector field.

- Base GRN: scATAC peaks, Cicero co-accessibility (>= 0.8, within 500 kb), motif scan with gimmemotifs or CisBP; or promoter-only base GRNs for ten species. (paper)
- Regression: Bayesian Ridge or Bagging Ridge (scikit-learn); coefficient P values filter edges. Propagation X' = X·B + C, default three iterations. (paper)
- Perturbation score = inner product of the simulated shift with the pseudotime differentiation vector. Built on velocyto.py; needs KNN imputation. (paper)

## 4. Data

(paper) Paul et al. myeloid progenitors (2,730 cells, 24 clusters); Dahlin (44,082 cells) and Setty (5,610 cells) haematopoiesis; Pijuan-Sala gastrulation (Tal1 KO); Farrell zebrafish atlas (38,731 cells). New zebrafish *flh* mutant and crispant scRNA-seq. GEO accessions not visible in the text I read.

## 5. Evaluation and results

- GRN benchmark vs 1,298 ChIP-seq datasets (80 regulators, five tissues) against WGCNA, DCOL, GENIE3, SCENIC: AUROC 0.66–0.85 (promoter base GRN), 0.73–0.91 (scATAC base GRN). At least 50 cells suggested. (paper)
- Spi1/Gata1 KO reproduced lineage switching; 85% of top 30 of a 90-TF systematic KO were reported myeloid regulators. (paper)
- Zebrafish *flh* mutants: notochord -98%, prechordal plate +38.6%, somite +41.3%; *lhx1a* crispants early notochord +70.2%, prechordal plate -24.7%. (paper)
- Baselines: no comparison to mean or linear perturbation baselines on Perturb-seq; the benchmark is GRN edge recovery, and validation is qualitative on cell-state composition. (my take)

## 6. Critical analysis

- Limitations (paper): only states present in the input; needs known motif and detectable TF expression; the score can oversimplify a TF's role (e.g. Elf1); proliferation effects are not predicted (missed Spi1 KO erythroid progenitor depletion); KO/LOF focus.
- Weaknesses I see (my take): linear, small-step propagation (three iterations) limits combinatorial and nonlinear effects; validation is mostly directional cell-composition, not per-gene effect size against held-out perturbation data; ChIP-seq edge AUROC does not test causal effect direction.
- What would change my mind: head-to-head on Replogle/Norman held-out perturbations beating a mean/linear baseline on per-gene effects.

## 7. Relevance to my research

- Related to the hypotheses on mechanistic operators vs learned models (see [explicit mechanistic operators](explicit-mechanistic-operators-virtual-cells.md), [E0.2](../04-experiments/perturbation-and-causality/E0.2-tf-knockout-targets)).
- Mini-experiments (each could become an experiment in `../04-experiments/`):
  1. Run CellOracle with a K562 promoter base GRN on the Replogle 2022 K562 essential data (public); predict TF-knockdown DE genes. Falsifiable: its Pearson delta on held-out TF perturbations does not exceed the train-mean baseline plus a ridge-on-TF-expression baseline.
  2. Swap the base GRN (scATAC-derived vs promoter-only vs random-edge shuffled with matched degree). Falsifiable: shuffled-GRN performance is within noise of the real GRN, meaning the prior adds nothing for this task.
  3. On Norman 2019 single-TF CRISPRa, compare CellOracle overexpression simulation to the linear baseline for the sign of the top-20 DE genes. Falsifiable: sign accuracy <= 60%.

## 8. Related work

SCENIC+ ([scenic-plus](scenic-plus.md)); CellRank 2 ([cellrank-2](cellrank-2.md)); [Norman 2019](norman-2019-genetic-interactions.md); [Replogle 2022](replogle-2022-genome-scale-perturb-seq.md); [GEARS](gears.md).

## Resources

- Code: https://github.com/morris-lab/CellOracle · Explorer: https://celloracle.org
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC9946838
