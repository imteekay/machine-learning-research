# SCMBench: benchmarking domain-specific and foundation models for single-cell multi-omics integration

> Wang Y., et al. *SCMBench: benchmarking domain-specific and foundation models for single-cell multi-omics data integration*. Nature Communications (2026). DOI: 10.1038/s41467-026-72570-x

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Publisher page gated; only the search-listing abstract was reachable. No per-method results were read.**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: many integration methods, domain-specific and foundation-model based. **(paper)**
- **Gap**: which to pick for which goal. **(paper)**
- **Approach**: 23 methods with optimized hyperparameters, assessed on integration accuracy, biomarker detection, trajectory inference and batch-effect correction. **(paper)**
- **Results**: not read (listing only).
- **Implications**: the stated goal is guiding method choice by analysis goal. **(paper)**

## 1. TL;DR

- **What**: a multi-omics integration benchmark including foundation models.
- **Why it matters for the virtual cell**: the "integration bar to beat" for the RNA+ATAC context input; shows whether FMs beat domain-specific models for multi-omics.
- **Main claim**: not available (abstract-level).

## 2–5. Problem, method, data, results

Not read. To check in the full text: whether a PCA/LSI-based baseline is included and whether metrics avoid silhouette ([silhouette shortcomings](./silhouette-shortcomings.md)).

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: hyperparameter optimization per method can favor flexible models. **(my take)**
- What would change my mind: baseline parity under held-out donors.

## 7. Relevance to my research

- Choose the Phase 3 integration baseline from the best domain-specific method here, then test the scFM variant.
- Hypotheses worth testing: *foundation-model integration beats MultiVI/WNN on paired RNA+ATAC only for rare cell types* (E3.2).

## 8. Related work

[Multitask benchmarking](./multitask-multimodal-benchmark.md), [scTranslation](./sctranslation-benchmark.md).

## Resources

- https://www.nature.com/articles/s41467-026-72570-x
