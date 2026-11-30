# Reliable single-cell perturbations explain and improve model performance

> Wang X., Kuipers J., Hugi F., Platt R. J., Beerenwinkel N. (ETH Zurich, SIB, Basel). *Reliable single-cell perturbations explain and improve model performance*. bioRxiv 10.64898/2026.08.11.744177 (2026, not peer reviewed). · Code: https://github.com/cbg-ethz/scReliability_paper.git (URL truncated in the fetched text; verify)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via an HTML full-text fetch (first 100k of 125k characters; the last 25k, the supplement and the repo not read).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read (main text, last 20% unread)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: per-perturbation *reliability* (split-half, Spearman-Brown corrected) and *specificity* (cosine-squared with the dataset's shared response) classify perturbations as unreliable, shared or specific; plus a *ceiling efficiency* score and a sample-size model for cells per perturbation. **(paper)**
- **Why it matters for the virtual cell**: most perturbations are too noisy to be ground truth. Reporting scores over all perturbations mixes predictable signal with measurement noise, and the model ranking depends on which perturbations are scored.
- **Main claim**: across 29 scPerturBench datasets (7,170 perturbation-condition pairs), 65% are unreliable, 11% shared, 24% specific; restricting evaluation to specific perturbations changes the top-ranked method in 5 of 8 settings; training on the reliable subset (about 55%) matches or beats training on all. **(paper)**

## 2. Problem it solves

Benchmarks average over all perturbations, including those where the measured effect is not reproducible (few cells, weak effect), and do not separate shared panel response from perturbation-specific effect. There is no principled way to know how many cells a perturbation needs. **(paper)**

## 3. Method

- **Reliability rho**: cells split randomly in half 100 times; each half gives a pseudobulk effect vs a similarly split control; Pearson between halves, median over splits, Spearman-Brown corrected. Unreliable if rho < 0.5. **(paper)**
- **Specificity phi** = cos^2(theta) between a perturbation's effect and the mean response of reliable perturbations (the fraction of variance on the shared axis; follows [Systema](./systema.md)). Shared if phi >= 0.5, otherwise specific. **(paper)**
- **Robustness**: an energy-distance reliability variant (rho_E >= 0) gives the same qualitative conclusion (specific fraction smaller or equal in 28 of 29 datasets). **(paper)**
- **Ceiling efficiency** eta = r_p / sqrt(rho_p) (correction for attenuation), on specific perturbations, averaged per dataset then across datasets. **(paper)**
- **Sample-size model**: rho(N) = N tau^2 / (N tau^2 + 1) with tau^2 the per-cell signal-to-noise; needed cells N* = rho0 / [tau^2 (1 - rho0)], fit from a pilot. **(paper)**

## 4. Data

The 29 scPerturBench datasets (from the Wei et al. benchmark, see [generalizable benchmark](./generalizable-perturbation-benchmark.md)) plus the Ahlmann-Eltze benchmark configurations. Example: Replogle K562 essential, n = 1,617: 1,117 unreliable, 500 reliable (20 shared, 480 specific). **(paper)**

## 5. Evaluation and results

- **Cell counts**: unreliable fraction is 84% with fewer than 50 cells and 10% with more than 500. The shared fraction stays 6 to 20% at all counts. Shared perturbations enrich proliferation programs (E2F targets, G2-M); specific ones span hypoxia, hormone response, lipid metabolism. **(paper)**
- **Re-ranking** (Wei and Ahlmann-Eltze benchmarks, 8 configurations): restricting to specific perturbations changes the top method in 5 of 8; in Wei genetic single, scGPT goes from rank 1 to 8, GenePert to 1, scELMo from 7 to 2, CPA from 6 to 4. Mean performance follows Shared > Specific > Unreliable in 39 of 41 method-benchmark combinations (shared perturbations are easiest because the shared axis is predictable). **(paper)**
- **Ceiling efficiency on specific perturbations**: about 0.3 to 0.6 (Wei) and 0.6 to 0.7 (Ahlmann-Eltze); no method separates strongly. **(paper)**
- **Training**: retraining the Wei linear model on three genetic datasets (75/25 split, 5 seeds) on the reliable subset matched or exceeded all-data training, about 13% better Wei MSE; GEARS and scGPT broadly tracked full data; specific-only training was consistently worse on the reliable test pool. **(paper)**
- **Design**: a one-parameter model fit to 5,343 perturbations with at least 100 cells has median R-squared 0.95; a 28-cell pilot predicts the full-data N* with r = 0.97 (87% within 2-fold; 60 cells reaches 94%); borrowing tau^2 across experiments for the same perturbation is only 25% within 2-fold (ICC about 0.69). Recommendation: more cells per perturbation over more perturbations at fixed budget. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: reliability means the average effect is stable under resampling, not that biology is informative; neither score validates biology; batch or capture effects shared by all cells of a perturbation pass both filters; thresholds (0.5) are principled but not universal and rankings can shift below rho = 0.5.
- **Weaknesses I see (my take)**:
  - Reliability uses random halves; [Shared clones](./shared-clones-random-halves.md) shows random halves inflate reproducibility in pooled screens through shared clones, so some "reliable" labels and the ceiling-efficiency denominators may be too generous. Evaluating a model against the ceiling sqrt(rho) assumes noise-only variation.
  - Filtering by reliability and then training on the reliable set can create a selection effect: strong-effect (often essential-gene) perturbations dominate, so the "improved model" may be better on strong perturbations only. A model that also handles weak real effects is not tested.
  - Specific vs shared threshold at cos^2 = 0.5 depends on how the "shared axis" is estimated from reliable perturbations, which themselves are mostly strong; circular but mild.
  - The ranking-change finding is a statement about the benchmark composition; whether the new top methods are truly better is not independently validated.
- **What would change my mind**: reliability labels recomputed with clone-aware replicates keeping the same classes, and the 5-of-8 ranking flips surviving a bootstrap over perturbations.

## 7. Relevance to my research

- Add to the harness: split-half rho with Spearman-Brown, per-class reporting, and ceiling-normalized scores; define the fraction of specific perturbations in each evaluation set. For design, estimate N* from a 30-cell pilot.
- Falsifiable mini-experiments (public data):
  1. On Replogle K562 essential, compute rho and phi per perturbation; stratify the E0.4 ridge model's centered Pearson by class. *Prediction: Shared > Specific > Unreliable, and the model-minus-mean gap on specific perturbations is the only class where it is clearly above zero; fails if the gap is also positive on unreliable ones (it would then be fitting noise).*
  2. Subsample cells per perturbation to 25, 50, 100, 200 and track the unreliable fraction. *Prediction: matches the paper's 84% to 10% trend; and the pilot-fit rho(N) curve predicts it within 2-fold for at least 80% of perturbations.*
  3. Rank 3 baselines (mean, ridge-on-embedding, kNN) on all vs specific-only test perturbations. *Prediction: the ordering changes on at least one dataset; if ordering is stable, the reliability filter does not matter for our harness.*

## 8. Related work

[Shared clones](./shared-clones-random-halves.md), [Systema](./systema.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md), [principled evaluation](./principled-evaluation-perturbation.md), [generalizable benchmark](./generalizable-perturbation-benchmark.md), [VCC / Turing test](./virtual-cell-challenge-turing-test.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.08.11.744177v1.full
