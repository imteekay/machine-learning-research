# Foundation models and representations

**Domain question.** What do pretrained single-cell models (and tiny ones trained from scratch) add over simple baselines such as HVG + PCA, and when do they transfer across species and label budgets?

**Used by proposals:** unified, multiomics. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Cross-species biology; Cell sentences and tokenization).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E2.1](./E2.1-mini-scgpt-vs-pca/) | Does a tiny scGPT beat HVG + PCA for annotation? | done (mini) | `scgpt_mini` |
| [E2.2](./E2.2-finetune-vs-lora/) | Does fine-tuning a pretrained scFM beat baselines, at what label budget? | done (H rejected) | `peft_mini` |
| [E2.4](./E2.4-cross-species-transfer/) | Do protein-language gene tokens transfer cell identity from mouse to human? | done | `uce_mini` |
| [E2.6](./E2.6-gene-tokens-and-rank-truncation/) | Does one-token-per-gene rank truncation keep the annotation signal? | done (H supported) | `gene_tokens_mini` |
