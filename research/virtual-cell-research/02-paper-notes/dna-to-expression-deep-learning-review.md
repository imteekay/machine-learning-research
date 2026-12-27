# Predicting gene expression from DNA sequence using deep learning models (Nat Rev Genet 2025)

> Barbadilla-Martínez L., Klaassen N., van Steensel B., de Ridder J. *Predicting gene expression from DNA sequence using deep learning models*. Nature Reviews Genetics 26, 666–680 (13 May 2025). DOI: 10.1038/s41576-025-00841-2 · No code.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (metadata only)
- **Read on**: 2026-12-27

**Evidence caveat**: the article page returned HTTP 503. Bibliographic details are from Crossref. Contents were **not read**.

## 1. TL;DR

- **What**: a review of deep-learning models that predict gene expression from DNA sequence (title).
- **Why it matters for the virtual cell**: (my take) sequence-to-expression models are the "regulatory grammar" side of the virtual cell. Master's H1 adds chromatin context to expression models, so how sequence models handle cell-type context is the nearest prior art.
- **Main claim**: not extracted (not read).

## 2–5. Problem, method, data, results

Not applicable until read. When reading, capture: which models are compared, whether cell-type generalization is tested, and whether the review discusses baseline strength.

## 6. Critical analysis

- Limitations (paper): unknown.
- Weaknesses I see (my take): reviews of fast-moving model families age quickly. Check against [AlphaGenome](./alphagenome.md) and [Borzoi](./borzoi.md), which the repo already covers.
- What would change my mind: if it documents systematic failures on variant-effect or cross-cell-type prediction, link it to the Evaluation Science track.

## 7. Relevance to my research

- Hypothesis worth testing: sequence-derived features as a cheap substitute for ATAC context when ATAC is missing (Phase 3 diagonal integration). Not yet an experiment.

## 8. Related work

- [AlphaGenome](./alphagenome.md), [Borzoi](./borzoi.md)
- [AIxBio roadmap mapping](../01-foundations/aixbio-roadmap-mapping.md)
