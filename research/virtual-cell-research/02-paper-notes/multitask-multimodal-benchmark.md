# Multitask benchmarking of single-cell multimodal omics integration methods

> Liu C., Yang P., et al. *Multitask benchmarking of single-cell multimodal omics integration methods*. Nature Methods (2025-10-13). DOI: 10.1038/s41592-025-02856-3 · PMC12615258 · Registered-report preprint: bioRxiv 2024.09.15.613149

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Nature page gated; summary from search excerpts. Per-method rankings not read.**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: many multimodal integration tools; four prototypical categories (vertical, diagonal, mosaic, cross). **(paper)**
- **Gap**: task-dependent rankings are unclear. **(paper)**
- **Approach**: 40 methods (18 vertical, 14 diagonal, 12 mosaic, 15 cross; counts as listed in the excerpt) on seven tasks (dimension reduction, clustering, batch correction, spatial registration, ...) and 86 datasets, via a registered report. **(paper)**
- **Results**: deep-learning methods are often more competitive but need more expertise and compute; only Matilda, scMoMaT and MOFA+ support marker feature selection among vertical methods; a decision tree and interactive site help method choice. **(paper)**
- **Implications**: rankings are task-dependent. **(paper)**

## 1. TL;DR

- **What**: a large, pre-registered integration benchmark.
- **Why it matters for the virtual cell**: choose the Phase 3 integrator by *task* (embedding for context vs feature selection for explanation).
- **Main claim**: no single method wins all tasks. **(paper)**

## 2–5. Problem, method, data, results

Not read beyond the excerpts.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: "86 datasets" with few donors each; unclear whether rankings are donor-held-out. **(my take)**
- What would change my mind: rank stability under donor-level splits.

## 7. Relevance to my research

- Use its decision tree to shortlist; verify under donor-held-out splits (E3.2).
- Hypotheses worth testing: *method ranking on RNA+ATAC changes between within-donor and held-out-donor evaluation*.

## 8. Related work

[SCMBench](./scmbench.md), [scTranslation](./sctranslation-benchmark.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615258/
