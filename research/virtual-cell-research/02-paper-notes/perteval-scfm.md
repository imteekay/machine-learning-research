# PertEval-scFM: benchmarking single-cell foundation models for perturbation effect prediction

> Wenteler A., Occhetta M., Branson N., Curean V., Huebner M., Dee W., Connell W., Chung S., Hawkins-Hooker A., Ektefaie Y., Valdez Córdova C., Gallagher-Syed A. *PertEval-scFM: Benchmarking Single-Cell Foundation Models for Perturbation Effect Prediction*. ICML 2025, PMLR 267:66633–66677.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only (PDF on a different host not fetched); no numbers.**

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scFMs are proposed for perturbation prediction. **(paper)**
- **Gap**: does zero-shot embedding help? **(paper)**
- **Approach**: standardized framework benchmarking zero-shot scFM embeddings against baseline models. **(paper)**
- **Results**: scFM embeddings give limited improvement over simple baselines, especially under distribution shift; the authors call for specialized models and higher-quality datasets covering more cell states. **(paper)**
- **Implications**: data breadth, not architecture, is the bottleneck. **(my take)**

## 1. TL;DR

- **What**: an embedding-evaluation benchmark.
- **Why it matters for the virtual cell**: it is cited in the proposal; supports using perturbation data for training rather than expecting zero-shot FM embeddings to carry it.
- **Main claim**: zero-shot scFM embeddings add little. **(paper)**

## 2–5. Problem, method, data, results

Abstract only.

## 6. Critical analysis

- Limitations: datasets not in abstract.
- Weaknesses I see: zero-shot frozen embeddings test a weaker setting than fine-tuning. **(my take)**
- What would change my mind: fine-tuned FMs beating baselines under shift.

## 7. Relevance to my research

- Supports E2.2 (fine-tune vs LoRA vs baselines) over zero-shot comparisons.
- Hypotheses worth testing: *the FM-vs-baseline gap is largest on unseen cell types and smallest in-distribution*.

## 8. Related work

[One PCA](./one-pca-still-rules-them-all.md), [zero-shot limitations](./zero-shot-scfm-limitations.md).

## Resources

- https://proceedings.mlr.press/v267/wenteler25a.html
