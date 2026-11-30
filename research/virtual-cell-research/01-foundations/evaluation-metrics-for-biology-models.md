# How to measure a biology / virtual-cell model

A working guide, built from the evaluation papers in `02-paper-notes/` and from what the experiments in `04-experiments/` showed. Evidence labels: **(exp)** = measured in an experiment here; **(note)** = from a paper note (several of those notes are abstract-level only, so treat them as pointers, not verified numbers).

## 1. The rule behind every metric: calibrate it first

A metric is only informative if it can tell a *useless* predictor from a *good* one. Before comparing models, score three references with it: a no-change / mean predictor, a shuffled-label predictor, and a strong simple baseline (additive, PCA, cell-type mean, neighbour smoothing). If the references are not clearly separated, the metric cannot rank models. ([calibrated metrics](../02-paper-notes/calibrated-metrics-dl-outperform.md), note)

- **(exp, E4.6)** On Norman doubles, global expression Pearson is 0.986–0.998 for every method, including *no change* (0.990). Delta Pearson on the top-20 DE genes spreads the same methods from 0 to 0.98.
- **(exp, E4.1)** The shared response saturates the usual top-50 metric: the same-context mean reaches the split-half noise ceiling (0.71 vs 0.70).

## 2. Perturbation prediction

| Metric | What it rewards | Failure mode | Use it with |
|---|---|---|---|
| Global Pearson / R² on expression | Matching the cell's baseline state | Saturated (E4.6) | never alone |
| Delta Pearson (pred − control vs true − control) | The change | Dominated by the generic response shared by all perturbations | centering (Systema-style) |
| Top-k DE delta Pearson, MSE | The strongest effects | Perturbed gene itself is trivially predicted from singles; top-k chosen from truth | exclude the perturbed genes (E4.6) |
| Centered / residual Pearson (subtract mean effect) | Target-specific response | Small effect sizes (0.05–0.2), noisy | shuffled-label and cross-context controls (E4.4) |
| Energy distance / MMD / Wasserstein | Whole distribution, heterogeneity | Unstable when the no-change distance is tiny; mode collapse can hide | normalise by the median no-change distance (E4.1); calibrated variants ([Diversity by Design](../02-paper-notes/diversity-by-design-mode-collapse.md)) |
| Interaction residual (pred − additive vs true − additive) | Non-additive biology | A no-change control already scores 0.415 because doubles are sub-additive (E4.6) | the control as reference |
| Direction / DE-gene overlap (AUPRC, sign accuracy) | Which genes move and which way | Threshold-dependent | per-perturbation, with a null |

Always add: the **mean baseline** (best on Replogle singles, E4.4), the **additive baseline** (best on Norman doubles, E4.6: top-20 delta 0.975 vs 0.79 for the mean), a **label-shuffled** model, and a **cross-context** reference (the same perturbation in another cell line, E4.4). Which baseline is hardest depends on the data, so name the one that was beaten. Systema ([note](../02-paper-notes/systema.md), abstract-level) and PerturBench ([note](../02-paper-notes/perturbench.md)) formalise the systematic-variation correction and standard OOD splits.

**Ground-truth quality.** Knockdown escape dilutes measured responses by (1 − e)² and differs by cell type ([escape fraction](../02-paper-notes/escape-fraction-crispr-screens.md), note). Report a **noise ceiling** (split-half with Spearman-Brown, E4.1) so "0.71" can be read against the best possible 0.70.

## 3. Embeddings and cell-state representations

- Standard scIB-style metrics (label-based bio conservation + batch mixing) can be gamed by label supervision; a supervised MLP scores best while its geometry is wrong, and scGraph (preserved cell–cell relations) flags it ([drifting islands](../02-paper-notes/drifting-islands-embedding-metrics.md), note). Silhouette is a poor integration score ([note](../02-paper-notes/silhouette-shortcomings.md), note).
- **(exp, E2.5)** Report batch leakage *per unit of biological signal*, with a random-init network and a shuffled-batch control: frozen Geneformer leaks 0.773 per unit of purity vs 0.800 for PCA; a random-init model still carries assay structure (0.28) and "wins" on leakage only because it has no signal. Also check nuisance covariates directly: log total counts are predicted with R² 0.97 from Geneformer vs 0.83 from PCA.
- **(exp, E2.1, E2.2)** The reference is HVG + PCA + a linear model; a representation must beat it, not just a random-init network. Small kNN benchmarks are unstable: the purity ordering flipped between 1,500 and 6,000 cells (E2.5).

## 4. Spatial and tissue models

- Random held-out-spot masking mostly measures local smoothness: a masked-spot GCN equals neighbour-mean smoothing (+0.003) and a shuffled graph drops it to 0; contiguous-block holdouts are far harder (0.07–0.10 vs 0.35–0.39) (E5.4). Use block or cross-section holdouts, plus a tuned kernel smoother as baseline (E5.3, E5.4).
- For niches, compare against hand-crafted neighbour smoothing and a shuffled graph (E5.1, E5.3).
- Harmonised benchmarks find no model wins across tasks and global perturbation Pearson ≈ 0.98–0.99 for all ([note](../02-paper-notes/harmonised-benchmarking-fms-sc-spatial.md)).

## 5. Multi-omics

- Score **within** a cell type, not only across: ATAC adds only 0.219 → 0.226 to total RNA correlation over the cell-type mean, because most signal is identity; within-type per-gene r is 0.034 (shuffled −0.002) (E3.4).
- Alignment: use tie-aware ranks for top-k and FOSCTTM; pooled FOSCTTM is confounded by pool composition (E3.2).
- Hold out **site and donor** together (donors overlap across sites).

## 6. Clinical and patient-level

- Split by **patient**, never by cell: cell-level split AUROC 0.89 vs patient-level 0.64; report the label-permutation 95th percentile beside every AUROC when n is small (E6.1).
- Report the gain over a *below-chance-aware* reference, not over 0.5.

## 7. Experiment selection / closed loop

- Plot **label-efficiency curves** (accuracy vs number of labelled perturbations) with random, diversity and shuffled-prior controls; the saving is the labels needed to match random's final accuracy (E6.5: 200 vs 550).
- Compare with a diversity rule (k-center) before crediting uncertainty.

## 8. Data leakage and trust

- Pretraining contamination: a per-cell audit found large overlaps between common benchmark datasets and a pretraining corpus ([scContam](../02-paper-notes/sc-pretraining-contamination-scontam.md), note; abstract-level only, verify before citing).
- Privacy: membership inference on synthetic data can reach AUC 1.0 when raw genes are copied ([note](../02-paper-notes/synthetic-sc-privacy-onek1k-camda.md)); see also E1.3.
- Pre-register the design after a pilot and before the confirmatory run, as in [pre-registered evaluation](../02-paper-notes/preregistered-external-eval-tfms.md) and every experiment README here. Pilots are not evidence (E2.5).

## 9. A minimal checklist for any new model

1. Metric calibration: no-change, mean, shuffled-label and strong-simple baselines scored with the same metric.
2. Split that matches the claim (unseen perturbation / site / donor / patient / spatial block), with leakage checks.
3. Centered or residual metric plus a distributional metric; raw Pearson only as a sanity check.
4. Noise ceiling (split-half, Spearman-Brown).
5. Confidence intervals (paired bootstrap over genes or perturbations; seeds), not single-split numbers.
6. Negative controls specific to the claim: shuffled graph, shuffled prior, random-init network.
7. Stratify by difficulty (train–test similarity, perturbation strength) before averaging.

## Open questions

- Which single metric best tracks usefulness for target discovery? None of the experiments tested a downstream-task metric (hit recovery, ranking of known targets).
- How should interaction metrics be referenced when sub-additivity is systematic?
- No agreed noise-ceiling protocol for sparse single-cell data (E3.4 lacked one).
