# Benchmarking algorithms for generalizable single-cell perturbation response prediction

> *Benchmarking algorithms for generalizable single-cell perturbation response prediction*. Nature Methods (2025). DOI: 10.1038/s41592-025-02980-0

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Nature page gated and no abstract found by search. Content below is from a related candidate only and is NOT confirmed to be this paper.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (unverified; title-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: many perturbation-response predictors exist. (roadmap: "generalization-focused benchmark") **(roadmap)**
- **Gap / approach / results**: not available. A search surfaced two possibly related benchmarks (not confirmed as this article): a bioRxiv preprint *A Systematic Comparison of Single-Cell Perturbation Response Prediction Models* (13 models, 25 datasets, 24 metrics; unseen single-gene perturbations, combinations and cross-cell-type transfer) and *scPerturBench* (27 methods, 29 datasets). **(search, unverified link to this paper)**
- **Implications**: if either is the source, the headline is that generalization is the bottleneck. **(my take, conditional)**

## 1. TL;DR

- **What**: a generalization-focused benchmark (per the roadmap).
- **Why it matters for the virtual cell**: OOD splits (unseen perturbation, unseen cell type) are the thesis question.
- **Main claim**: unknown; to be filled when the full text is accessible.

## 2–5. Problem, method, data, results

Not read.

## 6. Critical analysis

- Limitations: this note itself is provisional.
- What would change my mind: n/a until read.

## 7. Relevance to my research

- Use its task definitions (unseen perturbation, unseen cell type, combination) for E4.x splits once verified.
- Hypotheses worth testing: *ranking of methods differs by generalization axis (perturbation vs cell type)*.

## 8. Related work

[PerturBench](./perturbench.md), [VCBench](./vcbench-in-the-wild.md).

## Resources

- https://www.nature.com/articles/s41592-025-02980-0 · candidate: https://bm2-lab.github.io/scPerturBench-reproducibility
