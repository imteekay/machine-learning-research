# Cell2Sentence: teaching large language models the language of biology

> Levine D., Rizvi S. A., Lévy S., ..., Karbasi A., Dhodapkar R. M., van Dijk D. *Cell2Sentence: Teaching Large Language Models the Language of Biology*. ICML 2024, PMLR 235:27299–27325.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Only the PMLR abstract was read; the PDF was not fetched.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: LLMs are strong general models; scFMs need new architectures. **(paper)**
- **Gap**: reuse LLMs without changing architecture. **(paper)**
- **Approach**: convert expression to a "cell sentence": gene names ordered by expression, then fine-tune an existing LLM (GPT-2 in the abstract). **(paper)**
- **Results**: fine-tuned GPT-2 generates biologically valid cells and predicts cell types; no numbers in the abstract. **(paper)**
- **Implications**: rank-order tokenization (like Geneformer) as text. **(my take)**

## 1. TL;DR

- **What**: cells as text for LLMs.
- **Why it matters for the virtual cell**: opens the pretrained-LLM prior and a natural-language interface; cost is discarding expression magnitudes.
- **Main claim**: LLMs fine-tuned on cell sentences handle generation and annotation. **(paper)**

## 2–5. Problem, method, data, results

Not read beyond the abstract. Expression values are reduced to rank, so magnitude-dependent effects (fold changes) are lost *(my take, from the method description)*.

## 6. Critical analysis

- Limitations: unknown.
- Weaknesses I see: rank truncation loses low-expressed genes and magnitudes; see [CellVerse](./cellverse.md) for LLM weaknesses. **(my take)**
- What would change my mind: parity with PCA/HVG baselines on annotation at equal data.

## 7. Relevance to my research

- Hypotheses worth testing: *rank-only cell sentences lose the delta signal on lowly expressed genes versus value-binned tokens* (rank vs bins ablation).

## 8. Related work

[C2S-Scale](./c2s-scale.md), [Geneformer](./geneformer.md), [HEIMDALL](./heimdall.md).

## Resources

- https://proceedings.mlr.press/v235/levine24a.html
