# Toward next-generation machine learning and deep learning for spatial omics

> Zirem Y., Fournier I., Salzet M. (Univ. Lille / Inserm U1192). *Toward next-generation machine learning and deep learning for spatial omics*. Briefings in Bioinformatics 27(2):bbag131 (2026-03-28), review.

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. Abstract, intro and ML/DL foundations verbatim; the rest was a model-extracted summary (flagged).

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed
- **Read on**: 2026-11-30

## Research summary

- **Context**: no guidance on choosing ML/DL for spatial constraints and questions. **(paper)**
- **Approach**: comparative review across batch correction, resolution enhancement, segmentation, domain discovery, deconvolution, interpretability; a decision framework with five axes (modality, resolution, tissue architecture, annotation availability, application); seven emerging directions; tools named: Cellpose, StarDist, Squidpy, Scanpy, Tangram, BayesSpace. **(paper)**
- **Results**: no experiments or benchmark numbers; Key Points say GNNs and vision transformers beat classical ML on nonlinear spatial dependence, with no supporting evidence in the text read. **(paper/summary)**
- **Implications**: GNNs for neighborhoods, SSL/contrastive pretraining for spatial FMs, federated learning for patient data (summary-level). **(summary)**

## 1. TL;DR

- **What**: a method-selection review.
- **Why it matters for the virtual cell**: a decision grid for Phase 5 components.
- **Main claim**: choose methods by five axes; GNN/ViT preferred for nonlinear dependence (unsupported in text). 

## 2–5. Problem, method, data, results

Review.

## 6. Critical analysis

- Limitations (stated): no original experiments; some directions speculative (quantum-inspired, "de-sintering"); no data-availability statement. **(paper)**
- Weaknesses I see: the GNN/ViT superiority claim lacks evidence; treat as opinion. **(my take)**
- What would change my mind: benchmark evidence.

## 7. Relevance to my research

- Use the five-axis grid when choosing the neighbor-graph model for E5.1.
- Hypotheses worth testing: *a kNN-graph GNN beats a neighbor-mean-feature linear model on niche-level response prediction* (a baseline check for the GNN claim).

## 8. Related work

[perspective on spatial FMs](./perspective-spatial-foundation-models.md), [multimodal spatial omics review](./multimodal-spatial-omics-review.md).

## Resources

- https://academic.oup.com/bib/article/27/2/bbag131/8553189
