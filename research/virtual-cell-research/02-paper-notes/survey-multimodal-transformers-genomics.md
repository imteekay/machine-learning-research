# Multimodal foundation transformer models for multiscale genomics

> Khan et al., Martínez-de-Morentin, Alsabbagh, Maillo, Lagani, Gomez-Cabrero, Lehmann, Tegnér. *Multimodal foundation transformer models for multiscale genomics*. Nature Methods 23:299–311 (online 2025-12-01), Perspective. PubMed 41326819.

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from PubMed and a EurekAlert feature (secondary).**

- **Roadmap phase(s)**: [Appendix C](../00-plan/roadmap.md#appendix-c-surveys-to-keep-close)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Transformers are becoming foundational for multiscale biological data. (paper)
- **Approach**: Traces development from unimodal to multimodal models across genomic sequence and single-cell transcriptomics; proposes a modular 'Super Transformer' that uses cross-attention to integrate heterogeneous data types. (paper)
- **Results**: A resource and roadmap, no experiments.
- **Implications**: Architecture roadmap.

## 1. TL;DR

- **What**: Perspective on multimodal transformers.
- **Why it matters for the virtual cell**: Cross-attention as the integration mechanism between sequence and expression, matching the roadmap's sequence+ATAC direction.
- **Main claim**: A modular Super Transformer can integrate multiscale data. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: A proposal, untested. (my take) **(my take)**
- What would change my mind: A working Super Transformer beating separate models.

## 7. Relevance to my research

- Hypotheses worth testing: *cross-attention fusion of sequence and accessibility beats late fusion on held-out TF knockouts*.

## 8. Related work

[GET](./get-general-expression-transformer.md), [MIT multimodal course](./mit-multimodal-ai-course.md).

## Resources

- https://pubmed.ncbi.nlm.nih.gov/41326819/
