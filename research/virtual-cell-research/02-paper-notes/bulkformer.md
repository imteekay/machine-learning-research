# BulkFormer: a large-scale foundation model for bulk transcriptomes

> Kang et al. *BulkFormer: A large-scale foundation model for bulk transcriptomes*. Cell Systems (2026), DOI 10.1016/j.cels.2026.101657 (per a Hugging Face card; unverified) · bioRxiv 2025.06.11.659222 · weights on Hugging Face (37M–147M, MIT)

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts; Cell Systems page not reached.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Single-cell FMs handle bulk RNA-seq poorly.
- **Approach**: ~150M parameters over ~20,000 protein-coding genes, pretrained on >500,000 human bulk profiles; a GNN encodes gene–gene relationships from a biological knowledge graph, a Performer module captures global dependencies. (paper)
- **Results**: Reported to outperform single-cell models on six tasks: transcriptome imputation, disease annotation, prognosis, drug response, compound perturbation simulation, gene essentiality. (paper)
- **Implications**: Bulk is the clinical majority; a bulk FM with a gene graph is a baseline for patient-level tasks.

## 1. TL;DR

- **What**: Bulk-transcriptome FM with a gene graph prior.
- **Why it matters for the virtual cell**: Bulk expression is what clinical cohorts mostly have, so Phase 6 baselines must include bulk FMs.
- **Main claim**: A GNN+Performer bulk model beats single-cell FMs on bulk tasks. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Baselines in the excerpt are single-cell FMs, not bulk linear/PCA; numbers not read. (my take) **(my take)**
- What would change my mind: A bulk PCA/ridge baseline matching it.

## 7. Relevance to my research

- Hypotheses worth testing: *BulkFormer's six-task advantage disappears against bulk PCA+ridge*.

## 8. Related work

[Compass](./compass-immunotherapy.md), [GEARS](./gears.md) (GNN prior).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.06.11.659222
