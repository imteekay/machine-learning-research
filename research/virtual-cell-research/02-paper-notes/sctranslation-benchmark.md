# scTranslation: a comprehensive benchmark for single-cell multi-omics modality translation

> *scTranslation: A Comprehensive Benchmark for Single-Cell Multi-Omics Modality Translation*. KDD 2026; arXiv 2606.03906 (2026-06). Code: github.com/bunnybeibei/sctranslation

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **ACM page blocked (403); summary from search excerpts of the arXiv listing and repository README. No result numbers read; author list not captured.**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: methods translate between modalities (RNA↔ATAC, RNA↔protein). **(paper)**
- **Gap**: no systematic comparison across datasets, metrics and influencing factors. **(paper)**
- **Approach**: benchmark of six methods: BABEL, scButterfly, JAMIE, multiDGD, scPair, scDiffusionX on RNA–ATAC and RNA–ADT/protein; metrics include clustering (ARI, AMI, NMI, HOM) and others; argues single-metric reporting (e.g. MSE alone) misses cell-type resolution and batch effects. **(paper)**
- **Results**: not read.
- **Implications**: translation quality must be judged at cell-type and batch level, not MSE. **(my take)**

## 1. TL;DR

- **What**: a translation benchmark.
- **Why it matters for the virtual cell**: predicting ATAC from RNA (or the reverse) is the "missing modality" problem clinical RNA-only data poses.
- **Main claim**: single metrics mislead translation evaluation. **(paper)**

## 2–5. Problem, method, data, results

Not read in detail.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: ATAC is sparse and near-binary; translation methods can score well on cell-type clustering by predicting the type mean, a trivial baseline to include. **(my take)**
- What would change my mind: a type-mean baseline matching the best method.

## 7. Relevance to my research

- A type-mean baseline and a donor-held-out split should go in E3.2/E3.3.
- Hypotheses worth testing: *RNA→ATAC translation does not beat the cell-type mean accessibility profile at the single-cell level*.

## 8. Related work

[scTranslator](./sctranslator.md), [scLinguist](./sclinguist.md), [SCMBench](./scmbench.md).

## Resources

- https://arxiv.org/abs/2606.03906 · https://github.com/bunnybeibei/sctranslation
