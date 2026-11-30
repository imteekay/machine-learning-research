# X-Atlas/Orion: genome-wide Perturb-seq via a scalable fix-cryopreserve platform

> Huang A. C., Hsieh T.-H. S., Zhu J., et al., Sit R. V., Blocker A., Chu C. (Xaira Therapeutics, Foresite Labs). *X-Atlas/Orion: Genome-wide Perturb-seq Datasets via a Scalable Fix-Cryopreserve Platform for Training Dose-Dependent Biological Foundation Models*. bioRxiv 2025.06.11.659105 (2025-06-16). All authors are employees or former employees with Xaira equity.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only (full text returned HTTP 429).**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: Perturb-seq data is scarce and hard to scale, limiting virtual-cell models. **(paper)**
- **Gap**: a scalable, low-batch-effect platform. **(paper)**
- **Approach**: FiCS (Fix-Cryopreserve-ScRNAseq) Perturb-seq; two genome-wide screens targeting all human protein-coding genes. **(paper)**
- **Results**: ~8 million cells at >16,000 UMIs/cell; high sensitivity, low batch effects, recovers known pathways and complexes; sgRNA abundance proxies knockdown efficacy, and stratifying by it reveals dose-dependent genetic effects. **(paper)**
- **Implications**: models should represent dose, not binary perturbations. **(my take)**

## 1. TL;DR

- **What**: the largest public Perturb-seq atlas (claimed).
- **Why it matters for the virtual cell**: new genome-wide data beyond K562/RPE1, with *dose* information via sgRNA level.
- **Main claim**: sgRNA abundance gives a usable dose axis. **(paper)**

## 2–5. Problem, method, data, results

Not read beyond the abstract.

## 6. Critical analysis

- Limitations: unknown. Company-authored dataset paper.
- Weaknesses I see: sgRNA abundance as knockdown proxy needs validation by direct target mRNA; cell line choice is not stated in the abstract. **(my take)**
- What would change my mind: held-out-gene model gains on X-Atlas that replicate on Replogle.

## 7. Relevance to my research

- Dose-aware perturbation modeling; use the sgRNA stratification as a dose-response test.
- Hypotheses worth testing: *effect size increases monotonically with sgRNA-stratified knockdown for most genes; models that ignore dose lose accuracy on high-dose bins*.

## 8. Related work

[Replogle 2022](./replogle-2022-genome-scale-perturb-seq.md), [Tahoe-100M](./tahoe-100m.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.06.11.659105v1
