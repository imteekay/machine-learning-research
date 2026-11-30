# Towards principled evaluation of single-cell perturbation prediction models (scPertEval)

> Schäfer P. S. L., Reid K. A., Boldyga Z., Aksu E. D., Hakem H., Saez-Rodriguez J. *Towards Principled Evaluation of Single-Cell Perturbation Prediction Models*. bioRxiv 10.64898/2026.07.23.740433 (2026, not peer reviewed). Affiliations: Heidelberg, EMBL-EBI, Johns Hopkins, MPI Molecular Genetics, independent. · Code: https://github.com/Virtual-Cell-Research-Community/scPertEval

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via an HTML full-text fetch: only the first 100k of about 402k characters (taxonomy, protocol comparison, start of Section 6.3.4) were read; Table 2 values, later sections and conclusions are unread, and the repo was not opened. The author list comes from the fetched page.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: skimmed (first quarter of the full text)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a taxonomy of evaluation protocols (representation, metric family, cross-perturbation strategy, score transformation) plus quantitative criteria to assess protocols, plus the scPertEval package with reference implementations. **(paper)**
- **Why it matters for the virtual cell**: conflicting benchmark verdicts often come from protocol differences, not from models. A protocol should be justified by task and by whether it can separate a positive reference from a negative one.
- **Main claim**: protocol choice changes what a benchmark rewards; full-gene centroid metrics have limited dynamic range, retrieval metrics separate best, and DE-restricted centroid metrics help. **(paper)**

## 2. Problem it solves

Benchmarks disagree (deep models vs linear baselines, [Systema](./systema.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md), [PerturBench](./perturbench.md)). Protocols differ in normalization, gene set, population summary, metric and aggregation, and the choices are rarely stated. The authors make them explicit and ask which protocols are valid, interpretable, recover signal, complement each other and scale. **(paper)**

## 3. Method

- **Taxonomy (paper)**:
  - *Representation*: normalization; feature selection (highly expressed, HVG, DEG, target genes); embeddings (dataset-specific, pretrained, pathway); population summary (pseudobulk, cell groups, local neighborhoods); perturbation-effect isolation (reference centering or DE analysis).
  - *Metric families*: centroid, marginal distribution, joint distribution, composition, differential expression.
  - *Cross-perturbation strategies*: retrieval-based and effect-size evaluation.
  - *Score transformation and reporting*: baseline normalization, aggregation across perturbations and metrics, stratified reporting.
- **Assessment axes**: benchmark validity, task alignment and interpretability, signal recovery, complementarity, scalability/estimation error. Signal recovery is measured with the **dynamic range fraction (DRF)**, the same positive-vs-negative reference idea as [calibrated metrics](./calibrated-metrics-dl-outperform.md). **(paper)**
- **References**: no-change and training-mean (negative), control cells, technical duplicates (positive), and an "interpolated technical duplicate" that shrinks weakly DE genes toward the training mean. **(paper)**

## 4. Data

Seven public datasets: Wessels23, Replogle22 RPE1, Replogle22 K562, Nadig25 Jurkat, Nadig25 HepG2, ArcH1, Kaden25 RPE1. **(paper, Table 2 caption)** I did not check whether all are in the repo's dataset list; ArcH1 and Kaden25 are likely new to it.

## 5. Evaluation and results

Quantity compared: mean DRF per protocol across the seven datasets. **(paper)**

- Full-gene centroid metrics (Pearson, MSE on delta vectors or pseudobulks) often have limited DRF, i.e. they do not reliably separate positive from negative reference.
- DEG overlap and DE AUPRC also show limited dynamic range.
- Retrieval-based metrics give some of the strongest and most consistent separation.
- Joint distribution metrics: MMD and energy distance score substantially higher in a 50-dim PCA space than on the top 50 DEGs; Wasserstein-2 stays weak in both.
- Restricting centroid metrics to significant/top DEGs, or weighting genes by DE evidence, generally raises DRF.
- The only number I saw is an illustrative DRF of 3.7/4.6 ≈ 0.8 in a schematic; per-dataset DRF values (Table 2) were not read. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: DRF can be inflated by protocols focused on a few strongly responding genes, so it is a diagnostic, not a selector; reference centering inflates correlation when observed and predicted deltas share a reference (split-reference estimators help but add variance); leakage via embeddings fit on all data, pretraining overlap and related perturbations; DEG methods depend on the test and cell counts; retrieval on L1/L2 depends on effect scale (citing Liu et al.); no absolute ground truth for signal recovery.
- **Weaknesses I see (my take)**:
  - DRF rewards DE-restricted/weighted protocols, but those are the protocols most exposed to shared panel response ([Systema](./systema.md)); a protocol can score high DRF and still be won by the perturbed mean. DRF needs a "perturbed-mean" negative reference, not only no-change and training mean.
  - The positive reference (technical duplicate) is assumed independent of its twin; in pooled screens random halves share clones ([Shared clones](./shared-clones-random-halves.md)), which inflates DRF for exactly the high-DRF metrics.
  - It is a position-and-taxonomy paper: no new model evidence, so the "criteria" are as good as their assumptions. I could not read the conclusions.
- **What would change my mind**: model rankings that are stable across the protocols with DRF above a threshold, and replication of DRF ordering using clone-aware replicates.

## 7. Relevance to my research

- Adopt the taxonomy as the E0.4 harness checklist: every reported score states representation, gene set, reference, metric family, aggregation. Check the package for noise-ceiling and additive/mean baselines before reuse.
- Falsifiable mini-experiments (public data):
  1. Take one fixed predictor (ridge on gene embedding) and score it on Replogle RPE1 and K562 under 6 protocols (full-gene Pearson, DEG-weighted Pearson, DE AUPRC, retrieval rank, energy distance in PCA-50, energy distance top-50 DEG). *Prediction: the rank of ridge vs the training mean differs across protocols on at least one dataset; fails if all protocols agree on all datasets.*
  2. Compute DRF with and without the perturbed-mean as a third reference. *Prediction: DRF of DEG-weighted centroid metrics falls most.*
  3. Recompute retrieval metrics on L1 vs cosine distance after scaling effect norms by 2. *Prediction: L1 retrieval changes, cosine does not (checks the effect-scale caveat).*

## 8. Related work

[Evaluating models is far from straightforward](./evaluating-perturbation-far-from-straightforward.md) (E-distance vs Wasserstein), [calibrated metrics](./calibrated-metrics-dl-outperform.md), [Systema](./systema.md), [PerturBench](./perturbench.md), [Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.07.23.740433v1.full · https://github.com/Virtual-Cell-Research-Community/scPertEval · https://sciety.org/articles/activity/10.64898/2026.07.23.740433
