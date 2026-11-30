# Prov-GigaPath: a whole-slide foundation model for digital pathology from real-world data

> Xu H., et al. (Microsoft Research / Providence / UW). *A whole-slide foundation model for digital pathology from real-world data*. Nature 630:181–188 (2024). DOI: 10.1038/s41586-024-07441-w · PMC11153137

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Journal page gated; summary from search excerpts (PubMed, Microsoft Research).**

- **Roadmap phase(s)**: [Phase 6](../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context (already known)**: Slides are gigapixel; tile-level encoders do not see the whole slide.
- **Approach**: GigaPath adapts LongNet to model tens of thousands of tiles per slide; pretrained on 1.3B 256×256 tiles from 171,189 whole slides across 28 Providence cancer centers; open weights. (paper)
- **Results**: State of the art on 25 of 26 tasks (9 cancer-subtyping, 17 pathomics) with significant gains over the next best on 18; a vision-language extension uses pathology reports. (paper)
- **Implications**: Real-world clinical data scale is the route to slide-level patient predictions.

## 1. TL;DR

- **What**: Whole-slide FM on real-world data.
- **Why it matters for the virtual cell**: Slide-level context (long-range tile interactions) is the histology analog of tissue-level niche modeling.
- **Main claim**: Long-context slide models beat tile-averaging on 25/26 tasks. (paper)

## 2–5. Problem, method, data, results

Abstract-level only; see the research summary.

## 6. Critical analysis

- Weaknesses I see: Single-health-system data (Providence) risks site bias; license and task numbers not read. **(my take)**
- What would change my mind: Site-held-out evaluation of GigaPath features on a TCGA-vs-Providence split.

## 7. Relevance to my research

- Hypotheses worth testing: *slide-level long-context aggregation beats mean-pooling mainly for spatially heterogeneous tumors*.

## 8. Related work

[UNI](./uni-pathology-fm.md), [CONCH](./conch-pathology-vlm.md).

## Resources

- https://pubmed.ncbi.nlm.nih.gov/38778098/
