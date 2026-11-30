# HEIMDALL: a modular framework for tokenization in single-cell foundation models

> Haber E., Alam S., Ho N., Liu R., Trop E., Liang S., Yang M., Krieger S., Ma J. (Carnegie Mellon). *HEIMDALL: A Modular Framework for Tokenization in Single-Cell Foundation Models*. bioRxiv 2025.11.09.687403 (v3, 2026-04-12).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only (full text returned HTTP 429); numbers, datasets and baselines unknown.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: tokenizer design in scFMs is heuristic and entangled with other choices. **(paper)**
- **Gap**: a controlled study of tokenizer choices. **(paper)**
- **Approach**: decompose existing tokenizers into design choices (gene identity, expression encoding, ordering), pair with a minimal transformer backbone. **(paper)**
- **Results**: tokenizer design matters under distribution shift (cross-tissue, cross-species, cross-gene-panel cell-type classification; reverse perturbation prediction) and matters little when train and test match. **(paper)**
- **Implications**: tokenizers encode biological priors; "universal transfer" depends on a non-universal tokenizer interface. **(paper)**

## 1. TL;DR

- **What**: a modular tokenization testbed.
- **Why it matters for the virtual cell**: tokenization is "one of the most important and least studied design choices" (roadmap Phase 2); this is the controlled evidence.
- **Main claim**: tokenization matters mainly under shift. **(paper)**

## 2–5. Problem, method, data, results

Not read beyond the abstract. To check: which axis (gene identity, value encoding, order) dominates in which shift.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: a minimal backbone may hide interactions with scale; shifts tested are classification mostly. **(my take)**
- What would change my mind: the same ranking at larger scale and on forward perturbation prediction.

## 7. Relevance to my research

- Choose the Master's tokenizer by *shift* (unseen cell type, unseen tissue), not in-distribution accuracy.
- Hypotheses worth testing: *rank vs binned vs continuous value encoding differ by ≥ X macro-F1 only on held-out tissue* (extends E2.1).

## 8. Related work

[Geneformer](./geneformer.md), [scGPT](./scgpt.md), [GeneJepa](./genejepa.md) (Fourier values).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.11.09.687403v3
