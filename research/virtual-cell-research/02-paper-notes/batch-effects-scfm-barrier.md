# Batch effects remain a fundamental barrier to universal embeddings in scFMs

> Wang L., Zhang C., Zhang S. *Batch Effects Remain a Fundamental Barrier to Universal Embeddings in Single-Cell Foundation Models*. bioRxiv (2025-12-22). DOI: 10.64898/2025.12.19.695371

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only was read; methods, datasets and numbers are unknown.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scFMs are meant to give universal cell embeddings for a "cell universe". **(paper)**
- **Gap**: sparsity, noise and batch effects limit cross-dataset transfer. **(paper)**
- **Approach**: systematic evaluation of current scFMs across diverse batch scenarios. **(paper)**
- **Results**: scFMs fail to remove batch effects and batch signal persists in pretrained embeddings; post-hoc batch-centering partly improves alignment. **(paper)**
- **Implications**: future scFMs need explicit batch-correction mechanisms. **(paper)**

## 1. TL;DR

- **What**: a benchmark-style negative result on batch removal by scFMs.
- **Why it matters for the virtual cell**: pretraining on millions of cells does not make a backbone lab-invariant; the Master's backbone needs a batch strategy.
- **Main claim**: batch effects remain a fundamental barrier to universal embeddings. **(paper)**

## 2. Problem it solves

Tests whether scale alone gives batch-invariant representations.

## 3. Method

Not read beyond "systematic evaluation across batch scenarios".

## 4. Data

Not read.

## 5. Evaluation and results

Headline claims only (above). Batch-centering as a cheap baseline is the one actionable detail.

## 6. Critical analysis

- Limitations (paper): not stated in the abstract.
- Weaknesses I see: preprint; may depend on which integration metrics are used (see [silhouette shortcomings](./silhouette-shortcomings.md)). **(my take)**
- What would change my mind: a result that holds under local-mixing metrics and on held-out batches.

## 7. Relevance to my research

- Phase 2 backbone choice: always report batch metrics for zero-shot embeddings and the batch-centered variant.
- Hypotheses worth testing: *per-batch mean-centering of scFM embeddings closes most of the batch-ASW gap to scVI* (extends [E2.1](../04-experiments/E2.1-mini-scgpt-vs-pca/README.md)).

## 8. Related work

[Zero-shot scFM limitations](./zero-shot-scfm-limitations.md), [scPoli](./scpoli.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2025.12.19.695371v1
