# TheBioCollection: unified pre-training-scale LLM corpus for biology

> Authors from Trillion Labs, KAIST, SK Biopharmaceuticals, Lunit, AIGEN Sciences. *TheBioCollection: Unified Pre-Training Scale LLM Corpus for Biology*. arXiv 2607.08803 (v1 2026-07-09; v2 2026-07-15). Dataset: Hugging Face trillionlabs/TheBioCollection

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from search excerpts (Hugging Face/alphaXiv); benchmark numbers and methods not verified.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: LLMs lack unified biological pretraining data. (paper)
- **Approach**: A 52.6B-token corpus unifying small molecules, proteins, genomic sequences, cells and pathways: public commercially usable resources refined into self-contained descriptions, enriched with tool-computed properties, plus new instruction tasks; paired with TheBioCollection-Eval (recognition, generation, prediction across molecular, protein, genomic, cellular, cross-domain). Token counts exclude literature. (paper)
- **Results**: Training the Gravity-16B-A3B base model on the corpus more than doubles its overall Eval score with gains in every domain while preserving general language ability; an ablation beats further training on web text only. (paper)
- **Implications**: A corpus lets an LLM absorb biology across scales; cell-domain content is one of five.

## 1. TL;DR

- **What**: LLM-for-biology corpus.
- **Why it matters for the virtual cell**: Relevant to the LLM-bridge track: how much cell biology an LLM can absorb from text-form data, and its commercially usable licensing.
- **Main claim**: A unified corpus improves multi-domain biology LLMs. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Unverified numbers; the cell domain is converted to text, with the magnitude loss discussed in Cell2Sentence. (my take) **(my take)**
- What would change my mind: Held-out cellular tasks showing gains above a classical baseline.

## 7. Relevance to my research

- Hypotheses worth testing: *gains on the cellular domain are smaller than on protein/molecule domains*.

## 8. Related work

[Cell2Sentence](./cell2sentence.md), [CellVerse](./cellverse.md), [C2S-Scale](./c2s-scale.md).

## Resources

- https://arxiv.org/abs/2607.08803
