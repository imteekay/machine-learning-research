# scDrugMap: benchmarking large foundation models for drug response prediction

> Wang Q., Pan Y., Zhou M., Tang Z., Wang Y., Wang G., Song Q. *scDrugMap: Benchmarking Large Foundation Models for Drug Response Prediction*. arXiv 2505.05612 (2025-05-08); Nature Communications 2025 per the roadmap (journal version not confirmed)

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Abstract-level from the arXiv listing; the Nature Communications page was not reached.**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Drug-response prediction at single-cell resolution lacks FM benchmarks.
- **Approach**: Python CLI + web server; eight single-cell FMs and two LLMs; curated dataset of >326,000 cells (primary) + 18,800 (validation) across 36 datasets; pooled-data and cross-data settings; layer freezing and LoRA fine-tuning. (paper)
- **Results**: Pooled: scFoundation best (mean F1 0.971 frozen, 0.947 fine-tuned); cross-data: UCE best after fine-tuning (mean F1 0.774), scGPT best zero-shot (mean F1 0.858). (paper)
- **Implications**: Rankings change with the setting (pooled vs cross-data); the benchmark's first-of-its-kind status is the authors' claim.

## 1. TL;DR

- **What**: A drug-response FM benchmark.
- **Why it matters for the virtual cell**: Direct benchmark for the clinical drug-response endpoint, with cross-dataset generalization.
- **Main claim**: Which FM wins depends on pooled vs cross-data and frozen vs fine-tuned. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Pooled F1 0.97 suggests leakage-prone splits (cells from the same sample in train/test); no PCA/linear baseline in the excerpt. (my take) **(my take)**
- What would change my mind: Sample-level held-out splits and a PCA+LR baseline giving similar F1.

## 7. Relevance to my research

- Hypotheses worth testing: *pooled F1 drops sharply under sample-level splits and falls to cross-data levels*.

## 8. Related work

[CancerFoundation](./cancerfoundation.md), [UCE](./uce.md), [scGPT](./scgpt.md).

## Resources

- https://arxiv.org/abs/2505.05612
