# scPEFT: parameter-efficient fine-tuning of single-cell large language models

> He F., Fei R., Krull J. E., et al. *Harnessing the power of single-cell large language models with parameter-efficient fine-tuning using scPEFT*. Nature Machine Intelligence (2025). Preprint: bioRxiv 2025.04.21.649754 (PMC12045372); earlier: bioRxiv 2024.01.27.577455 · Code: github.com/SELECT-FROM/scPEFT, `pip install scpeft`

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Journal page gated; summary from the preprint abstract and a sciencecast summary.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scLLMs capture insights from atlases but zero-shot predictions are unreliable out of context. **(paper)**
- **Gap**: cheap adaptation without full fine-tuning. **(paper)**
- **Approach**: learnable low-dimensional adapters inserted into scLLMs; backbones scBERT, Geneformer, scGPT. **(paper)**
- **Results**: outperforms zero-shot and traditional fine-tuning in disease-specific, cross-species and under-characterized cell-population tasks; >96% fewer tuned parameters and less than half the GPU memory (sciencecast summary). **(paper)**
- **Implications**: adaptation to small clinical cohorts is affordable. **(my take)**

## 1. TL;DR

- **What**: PEFT (adapter) framework for scFMs.
- **Why it matters for the virtual cell**: perturbation and clinical adaptation need small data fine-tuning, and federated settings need small updates.
- **Main claim**: adapters beat full fine-tuning on out-of-context tasks at a fraction of the cost. **(paper)**

## 2–5. Problem, method, data, results

Details not read beyond the abstract. Check in the full text: label budgets, whether baselines include logistic regression on PCA, and per-backbone variance.

## 6. Critical analysis

- Limitations: not read.
- Weaknesses I see: the baseline bar for small-label tasks is a linear model on PCA/HVG; adapters must beat it ([simple models beat scFMs](./simple-models-beat-scfms.md)). **(my take)**
- What would change my mind: parity or loss against PCA+LR at small label budgets.

## 7. Relevance to my research

- Direct basis for [E2.2](../04-experiments/foundation-models/E2.2-finetune-vs-lora/README.md) (fine-tune vs LoRA by label budget).
- Hypotheses worth testing: *adapters beat PCA+LR only above a label budget threshold*.

## 8. Related work

[CLIFTI-GPT](./clifti-gpt.md), [scGPT](./scgpt.md), [Geneformer](./geneformer.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12045372/ · https://github.com/SELECT-FROM/scPEFT
