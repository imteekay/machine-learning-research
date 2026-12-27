# Computational strategies for cross-species knowledge transfer and translational biomedicine

> Yuan H., Mancuso C., Johnson K., Braasch I., Krishnan A. *Computational strategies for cross-species knowledge transfer and translational biomedicine*. arXiv 2408.08503 (2024-08-16; revised 2025-11-04); PMC11343225. The roadmap cites Nature Methods 2025; that link was not confirmed.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from the arXiv/PMC listing.**

- **Roadmap phase(s)**: [Appendix C](../00-plan/roadmap.md#appendix-c-surveys-to-keep-close)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Research organisms inform human biology, but evolutionary divergence hinders transfer. (paper)
- **Approach**: Review organized around four questions: transferring disease and gene annotations, finding functionally equivalent molecular components, inferring equivalent perturbed genes or gene sets, and matching cell types across species; introduces 'agnology' (functional equivalence without shared evolutionary origin); compiles benchmark datasets and databases. (paper)
- **Results**: No experiments.
- **Implications**: Mouse→human translation, directly relevant to Phase 2 cross-species embeddings and E2.4.

## 1. TL;DR

- **What**: Cross-species transfer review.
- **Why it matters for the virtual cell**: It defines what must transfer: perturbation equivalence and cell-type equivalence, not only genes.
- **Main claim**: Agnology, not orthology alone, is the target. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Review; not read in detail. (my take) **(my take)**
- What would change my mind: n/a

## 7. Relevance to my research

- Hypotheses worth testing: *cross-species transfer of a perturbation response is better for agnologous gene sets than for 1:1 orthologs only*.

## 8. Related work

[UCE](./uce.md), [TranscriptFormer](./transcriptformer.md), [E2.4](../04-experiments/foundation-models/E2.4-cross-species-transfer/README.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11343225/
