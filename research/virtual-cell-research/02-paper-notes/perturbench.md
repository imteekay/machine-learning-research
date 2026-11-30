# PerturBench: benchmarking ML models for cellular perturbation analysis

> Wu Y., Wershof E., Schmon S. M., Nassar M., Osiński B., Eksi R., Yan Z., Stark R., Zhang K., Graepel T. (Altos Labs; UCL). *PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis*. NeurIPS 2025 (Datasets & Benchmarks); arXiv 2408.10609 (v4, 2025-10-24).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Read abstract + HTML to §4.2.1; results summary-level.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (method-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: inconsistent benchmarks; mode collapse hidden by fit metrics. **(paper)**
- **Approach**: modular codebase; models CPA*, SAMS-VAE*, BioLord*, GEARS, scGPT embeddings; baselines Linear, Latent Additive, Decoder-Only; rank metrics (ordering perturbations) beside RMSE and cosine; datasets Srivatsan20, Norman19, Frangieh21, Jiang24, McFaline-Figueroa23, OP3. **(paper)**
- **Results (summary-level)**: Norman19 Latent Additive cosine LogFC 0.79, rank 0.005 vs Linear 0.60, 0.035; Jiang24 Decoder cosine 0.64, rank 0.32 (no published model matches simple baselines on rank); Srivatsan20 Decoder (Cov) cosine 0.30 but rank 0.47 (near random 0.5), illustrating collapse; no model reaches rank <0.40 in data scaling. **(paper, summary)**
- **Implications**: rank metrics expose collapse; simple baselines competitive. **(paper)**

## 1. TL;DR

- **What**: a harness with OOD splits and rank metrics.
- **Why it matters for the virtual cell**: the standard evaluation template with collapse detection.
- **Main claim**: no single winner; simple baselines are competitive on rank. **(paper)**

## 2–5. Problem, method, data, results

As above.

## 6. Critical analysis

- Limitations (paper): DEG recall poor for all; decoder-only models cannot model variance; re-implementations, results depend on tuning. **(paper)**
- Weaknesses I see: scaling-law remark is a hypothesis only. **(my take)**
- What would change my mind: full-distribution predictors changing the ranking.

## 7. Relevance to my research

- Add a rank metric to the E0.4 harness.
- Hypotheses worth testing: *rank metrics separate co-expression MLP from shuffled MLP more sharply than Pearson*.

## 8. Related work

[VCBench](./vcbench-in-the-wild.md), [Systema](./systema.md), [CPA](./cpa.md).

## Resources

- https://arxiv.org/abs/2408.10609
