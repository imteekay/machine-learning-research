# Tokenization and deep learning architectures in genomics: a comprehensive review

> Testagrose C., Boucher C. *Tokenization and deep learning architectures in genomics: A comprehensive review*. Computational and Structural Biotechnology Journal (2025-07-28). DOI: 10.1016/j.csbj.2025.07.038 · PMC12356405

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts.**

- **Roadmap phase(s)**: [Appendix C](../00-plan/roadmap.md#appendix-c-surveys-to-keep-close)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Architectures and tokenization co-evolved in genomics. (paper)
- **Approach**: Survey of models and sequence-representation (tokenization) strategies; critique: some tokenizers reduce scalability through naive representation, some model motifs incorrectly, some are borrowed from NLP without adaptation; calls for more biologically relevant tokenization. (paper)
- **Results**: No experiments.
- **Implications**: Tokenization lessons from DNA for cell models.

## 1. TL;DR

- **What**: Tokenization review.
- **Why it matters for the virtual cell**: Parallels the roadmap's concern that gene-token and value encoding in scFMs are under-studied (see HEIMDALL).
- **Main claim**: Biology-aware tokenization is needed. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Not read in detail. (my take) **(my take)**
- What would change my mind: n/a

## 7. Relevance to my research

- Hypotheses worth testing: *tokenizers designed for biological motifs beat NLP-style tokenizers on regulatory tasks*.

## 8. Related work

[HEIMDALL](./heimdall.md), [Genome LM review](./survey-transformers-genome-language-models.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12356405/
