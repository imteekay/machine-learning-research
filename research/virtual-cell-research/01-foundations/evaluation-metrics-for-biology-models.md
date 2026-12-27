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

Always add: the **mean baseline** (best on Replogle singles, E4.4), the **additive baseline** (best on Norman doubles, E4.6: top-20 delta 0.975 vs 0.79 for the mean), a **label-shuffled** model, and a **cross-context** reference (the same perturbation in another cell line, E4.4). Which baseline is hardest depends on the data, so name the one that was beaten. See section 10 for what the full-text reads of Systema, PerturBench and the calibration papers say.

**Ground-truth quality.** Knockdown escape dilutes measured responses by (1 − e)² and differs by cell type ([escape fraction](../02-paper-notes/escape-fraction-crispr-screens.md), note). Report a **noise ceiling** (split-half with Spearman-Brown, E4.1) so "0.71" can be read against the best possible 0.70.

## 3. Embeddings and cell-state representations

- Standard scIB-style metrics (label-based bio conservation + batch mixing) can be gamed by label supervision; a supervised MLP scores best while its geometry is wrong, and scGraph (preserved cell–cell relations) flags it ([drifting islands](../02-paper-notes/drifting-islands-embedding-metrics.md), note; full text read). Silhouette is a poor integration score ([note](../02-paper-notes/silhouette-shortcomings.md), note).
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
- Split by similarity component, not by row: [NanoFold](../02-paper-notes/nanofold.md) keeps MMseqs2 clusters and PDB entries whole, stratifies on metadata and seals the test labels (protein domain; partial read, see [I24](./insights-and-open-questions.md)). Report seed spread before calling a small gap a separation.
- Pre-register the design after a pilot and before the confirmatory run, as in [pre-registered evaluation](../02-paper-notes/preregistered-external-eval-tfms.md) and every experiment README here. Pilots are not evidence (E2.5).

## 9. A minimal checklist for any new model

1. Metric calibration: no-change, mean, shuffled-label and strong-simple baselines scored with the same metric.
2. Split that matches the claim (unseen perturbation / site / donor / patient / spatial block), with leakage checks.
3. Centered or residual metric plus a distributional metric; raw Pearson only as a sanity check.
4. Noise ceiling (split-half, Spearman-Brown).
5. Confidence intervals (paired bootstrap over genes or perturbations; seeds), not single-split numbers.
6. Negative controls specific to the claim: shuffled graph, shuffled prior, random-init network.
7. Stratify by difficulty (train–test similarity, perturbation strength) before averaging.

## 10. What the metrics literature says (full-text reads)

Status of each source is in its note; items marked *partial* were not read to the end.

**Perturbation metrics**
- **Systematic variation** ([Systema](../02-paper-notes/systema.md), read): current methods barely beat a perturbed-mean baseline. Dataset-level r is 0.91 for fine-tuned scGPT and 0.95 for GEARS, which mostly reflects shared response. Fix: re-reference to the perturbed centroid and score *centroid accuracy* (does the prediction identify the right perturbation).
- **Baselines** ([PEREGGRN](../02-paper-notes/peregrn-expression-forecasting-benchmark.md), read): the training-mean baseline is almost always the top performer on held-out genetic perturbations. ([CRISPR-informed mean](../02-paper-notes/crispr-informed-mean-simple-controls.md), read): setting the target to 0 (CRISPRi) or doubling it (CRISPRa) on top of the mean beats GEARS and scGPT; scGPT pretraining added nothing (PD difference 0.004, P = 0.89). Always include this control.
- **Calibration** ([calibrated metrics](../02-paper-notes/calibrated-metrics-dl-outperform.md), read with gaps): MSE and control-referenced Pearson are miscalibrated. With calibrated metrics (WMSE, weighted R², NIR) deep models *do* beat the mean, control and linear baselines. So the negative-result papers and this rebuttal disagree because of metric choice, not only models.
- **Protocol** ([principled evaluation](../02-paper-notes/principled-evaluation-perturbation.md), skimmed): full-gene centroid metrics have low dynamic range; retrieval metrics separate models best; energy distance and MMD work better in PCA space than on top-50 DE genes. ([PerturBench](../02-paper-notes/perturbench.md), read): fit metrics hide mode collapse; a rank metric exposes it.
- **Reliability and ceilings** ([reliable perturbations](../02-paper-notes/reliable-perturbations-ceiling-efficiency.md), read; last 25k characters unread): 65% of perturbations are unreliable across 29 datasets; scoring only perturbation-specific ones changes the top method in 5 of 8 settings. ([shared clones](../02-paper-notes/shared-clones-random-halves.md), read, single-author): random cell halves share clones, so null perturbations look reproducible in 99% of random halves vs 49% between independent sgRNAs. Split-half ceilings built from random cell halves are therefore inflated; use independent guides or replicates (this qualifies the split-half ceiling used in E4.1).

**Embedding and integration metrics**
- **Silhouette** ([note](../02-paper-notes/silhouette-shortcomings.md), read preprint): batch ASW stays near maximum even for an overcorrected simulation; use CiLISI/BRAS and pair local mixing with ARI/NMI.
- **Label gaming** ([drifting islands](../02-paper-notes/drifting-islands-embedding-metrics.md), read): a label-trained MLP tops all 12 scIB metrics on 11 atlases while distorting structure; scGraph is the complement.
- **Within-type variation** ([scIB-E](../02-paper-notes/scib-e-intra-celltype-conservation.md), read v1): scIB misses intra-cell-type variation; add PCR-comparison and Jaccard indices.
- **Ontology-aware** ([Cell-Ontology metrics](../02-paper-notes/scfm-benchmark-ontology-metrics.md), read): scGraph-OntoRWR, LCAD and ROGI reorder six scFMs relative to scIB and track downstream utility better; risk of circularity, since a benchmarked model's text encoder is used in the metric.
- **Batch in scFMs** ([note](../02-paper-notes/batch-effects-scfm-barrier.md), read): 8 scFMs underperform Harmony and scVI on scIB (except scCello), and batch is more decodable from scFM embeddings; per-batch mean-centering helps only partly (matches E2.5).
- **Multi-omics and translation** ([scMBench](../02-paper-notes/scmbench.md), partial; [translation benchmark](../02-paper-notes/sctranslation-benchmark.md), read): no universally best method; high PCC coexists with large MSE, and distribution metrics improve under dropout because models regress to the mean; no cell-type-mean baseline was used.

**Spatial and regulatory**
- **Spatial FMs** ([SAFFRON](../02-paper-notes/spatial-fm-multiscale-evaluation.md), read): only Novae learns global gradients better than baselines (median |rho| 0.72 vs 0.39); no spatial FM beats PCA or a gene-SAE baseline on local microenvironment variation (consistent with E5.3, E5.4).
- **SVGs** ([benchmark](../02-paper-notes/svg-benchmark-spatially-variable-genes.md), read): SPARK-X best, Moran's I a strong baseline, most methods have poorly calibrated p-values.
- **GRNs** ([geneRNIB](../02-paper-notes/genernib-grn-benchmark.md), read about 63%): scoring without a true network; expression-only methods match multiome methods and foundation models.

**Corrections.** An earlier note claimed Islander was lowest on scGraph in 7 of 11 atlases; that figure is not in the paper text and was withdrawn. Still shallow: [informed batch correction](../02-paper-notes/informed-batch-correction.md) (paywalled Perspective, abstract only).

**Genomic language models (DNA)** (from [Living Models post](../02-paper-notes/genomic-language-benchmarking-livingmodels.md), read; blog by the authors of the top-ranked model, so treat rankings as vendor-authored). Tag (note) = synthesis, not an experiment here.

| Metric / protocol | What it rewards | Failure mode | Use with |
| --- | --- | --- | --- |
| Recall@top-k% of a causal SNP among candidates ([causal-variants](../02-paper-notes/causal-variants-botanic1-benchmark.md)) | ranking the one experimentally validated variant high | tie handling decides baselines (PhyloP ties a median of 39 top variants); SNPs only | PhyloP/PhastCons/VEP, shuffled ranking |
| Zero-shot LLR scoring | no task-specific training | scoring rule differs across models (unidirectional Evo2 vs masked models); the post rescored with an unpublished "corrected" LLR | same scoring rule for every model |
| Mean rank / mean percentile rank across tasks ([DNALLM-Mark](../02-paper-notes/dnallmmark.md), PlantCAD2) | one number across many tasks | depends on which models ran which tasks; hides effect sizes | MinMax / z-score aggregates, leave-one-task-out |
| Median per-gene Pearson across contexts (CROP-1) | within-gene, across-context signal | 86% of test genes were training genes; a no-DNA kNN on the gene's own labels scores 0.716 | no-DNA baseline, new-gene split |
| Per-gene across-individual Pearson + sign check ([Sasse 2023](../02-paper-notes/sasse-2023-enformer-per-individual.md)) | predicting direction of variant effect | genome-wide R of 0.58 coexists with mean per-gene R = 0.01 and 33% of significant genes anti-correlated | PrediXcan-style linear baseline |
| Entity-grouped splits ([TargetFinder](../02-paper-notes/xi-beer-2018-targetfinder-leakage.md)) | generalisation to unseen chromosomes/promoters | random CV: F1 0.84 vs 0.13 chromosome-sorted | report the random-vs-grouped gap as a leakage score |
| Trivial baselines: GC/coding overlap, k-mer model, annotation-only, random-init network, majority class | detecting shortcuts | majority stop-codon baseline (0.466) beat every model on one PlantCAD2 task | freeze the task before testing models |
| Protocol choice (probe vs fine-tune, layer selected on validation not test) | fair comparison | picking the best layer on the test split improves rank (RiceBenchmark) | same tuning budget per model |

## Open questions

- Which single metric best tracks usefulness for target discovery? None of the experiments tested a downstream-task metric (hit recovery, ranking of known targets).
- How should interaction metrics be referenced when sub-additivity is systematic?
- No agreed noise-ceiling protocol for sparse single-cell data (E3.4 lacked one), and random-half ceilings are inflated by shared clones (see section 10).
- Do calibrated metrics (WMSE, NIR) and centroid-accuracy agree on model ranking? Untested here.

## Normalized recovery, DEG R2 and hit enrichment (from the CellGemma note)

(note) [cellgemma](../02-paper-notes/cellgemma.md): **Normalized Recovery** rescales a metric to 0 at the unperturbed control and 1 at empirical replicate agreement, because ceilings differ by assay (0.59 on L1000, 0.98 on Norman), so raw Pearson-delta values cannot be compared across datasets. **Benchmark Score** scores unsupported splits as zero, which rewards coverage and is not a fidelity measure; report both. **DEG R2 at k = 20 / 100** exposes that all published learned models fall below the no-change control on top-gene magnitude, while ROC-AUC (ranking) looks fine, so choose the metric family to match the claim. Ranking-only output (a truncated gene list) loses on genome-wide ROC-AUC and PR-AUC.

Gaps I would insist on **[mine]**: confidence intervals over perturbations (the card's "±" is undefined), a linear model with the same priors, and for virtual screens a hit-rate-versus-k curve against a random-compound arm and with same-mechanism drugs removed (tested in E6.7). [E6.7](../04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md) now tests hit recovery: a ridge model that beats mean-shift by +0.015 Pearson (E4.7) has top-20 enrichment of 0.86x to 0.95x vs random 1x, a Tanimoto-neighbour baseline 1.3x to 1.5x and an oracle 3x, so Pearson on delta does not forecast screening value.

## A screening-evaluation recipe (from E6.7)

For any virtual screen: (1) fix the hit definition and target program before scoring a model (E6.7: 9 MHC-I genes, hit = training q90 and above zero); (2) one screen per context (cell line), top-k precision and enrichment = mean precision / mean base rate; (3) arms: random, the context prior (note it ties for unseen drugs), the model, a same-chemistry nearest-neighbour baseline, and an oracle ceiling from other contexts labelled as not a predictor; (4) two regimes: random drug holdout and whole-mechanism holdout; (5) hit-rate-vs-k curves, not a single number; (6) bootstrap over screens but also repeat splits, since random arms moved by about 0.1 between code revisions; (7) an effect-size floor in decision rules: a +0.0075 Pearson gain had a CI excluding zero with 378 drugs and is negligible. Results to calibrate against: ridge 0.86x to 0.95x, Tanimoto 5-NN 1.33x to 1.52x, oracle about 3x ([E6.7](../04-experiments/closed-loop-and-translation/E6.7-virtual-screen-hit-enrichment/README.md)).
