# KRONOS: a foundation model for spatial proteomics

> Shaban M., Chang Y., ..., Mahmood F. (60 authors). *KRONOS: A Foundation Model for Spatial Proteomics*. arXiv 2506.03373 (2025-06-03).

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Abstract only.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract only)
- **Read on**: 2026-11-30

## Research summary

- **Context**: foundation models are little used for multiplexed protein imaging. **(paper)**
- **Approach**: self-supervised pretraining adapted to high-dimensional, multi-channel imaging; segmentation-free patch-level processing; representations at cell, microenvironment and tissue scales; also an image reverse-search engine. **(paper)**
- **Data**: >47M patches, 175 protein markers, 16 tissue types, 8 fluorescence platforms. **(paper)**
- **Results**: "state-of-the-art" cell phenotyping, treatment-response prediction and retrieval across 11 independent cohorts, data-efficient; no numbers in the abstract. **(paper)**
- **Implications**: an imaging-side representation reference. **(my take)**

## 1. TL;DR

- **What**: spatial-proteomics FM.
- **Why it matters for the virtual cell**: proteins are the functional layer (RNA–protein discordance); segmentation-free, multi-scale encoding fits niche-aware modeling and clinical treatment-response prediction.
- **Main claim**: a single pretrained model transfers across panels, tissues, platforms. **(paper)**

## 2–5. Problem, method, data, results

Abstract only; baselines not stated.

## 6. Critical analysis

- Limitations: none stated in abstract.
- Weaknesses I see: image-based protein model, not transcriptomic; no perturbation use; "SOTA" baselines unknown. **(my take)**
- What would change my mind: results versus a simple per-marker-mean + kNN baseline.

## 7. Relevance to my research

- Phase 5/6: protein-layer features for tumor microenvironment response prediction.
- Hypotheses worth testing: *segmentation-free patch embeddings predict treatment response above cell-type-composition features alone*.

## 8. Related work

[Spatium](./spatium.md), [HEX](./hex-virtual-spatial-proteomics.md), [virtual tissues](./virtual-tissues-virtues.md).

## Resources

- https://arxiv.org/abs/2506.03373
