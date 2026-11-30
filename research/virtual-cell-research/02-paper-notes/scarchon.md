# scArchon: a scalable benchmarking framework for single-cell perturbation models

> *scArchon* (preprint: *Tracking biological hallucinations in single-cell perturbation predictions using scArchon, a comprehensive benchmarking platform*, bioRxiv 2025.06.23.661046; Genome Biology 2026, DOI 10.1186/s13059-026-04104-z per the roadmap). Code: github.com/hdsu-bioquant/scArchon; Zenodo release 2026-04-27.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Genome Biology page gated; summary from search excerpts of the preprint and Zenodo record. The journal version was not confirmed.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: many perturbation predictors with conflicting installs and metrics. **(paper)**
- **Approach**: a modular, Snakemake-based benchmarking platform, each tool in its own environment; nine tools in the preprint. **(paper)**
- **Results**: models with favorable quantitative scores may fail to retain key biological perturbation signatures ("biological hallucinations"), so gene-level evaluation is advocated; a secondary summary says trVAE, scGen, scPRAM and scVIDR were robust across datasets while other tools sometimes fell short of linear or control baselines. **(paper / secondary, unverified)**
- **Implications**: tooling to run many models fairly. **(my take)**

## 1. TL;DR

- **What**: reproducible benchmark platform.
- **Why it matters for the virtual cell**: the E0.4 harness idea at scale; gene-level evaluation addresses hallucination.
- **Main claim**: aggregate scores hide lost biology. **(paper)**

## 2–5. Problem, method, data, results

Not read in detail. A blog's claim that ~half the models underperform a mean baseline is unverified.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: older generative VAEs (scGen, trVAE) doing well again suggests the task difficulty in the included datasets is low. **(my take)**
- What would change my mind: results holding on OOD splits.

## 7. Relevance to my research

- Candidate runner for Phase 4 comparisons; gene-level checks complement Systema.
- Hypotheses worth testing: *top-DEG recovery separates models that agree on whole-transcriptome Pearson*.

## 8. Related work

[scGen](./scgen.md), [PerturBench](./perturbench.md), [VCBench](./vcbench-in-the-wild.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.06.23.661046 · https://github.com/hdsu-bioquant/scArchon
