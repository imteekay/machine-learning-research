# A perspective on developing foundation models for analyzing spatial transcriptomic data

> Liu T., Hao M., Liu X., Zhao H. *A perspective on developing foundation models for analyzing spatial transcriptomic data*. Quantitative Biology 13(4):e70010 (2025-06-13). PMC12806139. (The roadmap line also lists Zirem Y., Fournier I., Salzet M., *Toward next-generation ML and DL for spatial omics*, Briefings in Bioinformatics 27(2):bbag131, 2026-03-28 — covered in its own note [ml-dl-spatial-omics-review](./ml-dl-spatial-omics-review.md).)

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Publisher blocked; summary from PMC/press abstract excerpts.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: skimmed (abstract level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: does spatial transcriptomics (ST) need its own foundation model? **(paper)**
- **Argument**: ST has not yet produced an FM yielding novel validated discoveries; ST data lack sequence-like structure, are noisy and costlier than scRNA-seq, so single-cell models can't simply be reused. Two model types: sequence-based models pretrained on ST (Nicheformer, CellPLM) and knowledge-based models adapting LLMs/multimodal models (QuST-LLM, Geneverse), plus hybrids (spEMO, scGPT-spatial). **(paper)**
- **Recommendations**: high-quality diverse training data; pretraining objectives for non-sequential data; benchmarks beyond low-level tasks; open-source models at multiple scales with demos. **(paper)**
- **Implications**: matches the roadmap's skepticism about spatial FMs. **(my take)**

## 1. TL;DR

- **What**: a perspective with a taxonomy.
- **Why it matters for the virtual cell**: names the objective-design gap for non-sequential spatial data.
- **Main claim**: no validated discoveries yet; data and objectives are the bottleneck. **(paper)**

## 2–5. Problem, method, data, results

Perspective, no experiments.

## 6. Critical analysis

- Weaknesses I see: no quantitative comparison; "needs its own FM" is argued, not tested (see [reusability report](./sc-to-spatial-ssl-reusability.md) for the empirical side). **(my take)**
- What would change my mind: a spatial FM with a validated discovery.

## 7. Relevance to my research

- Hypotheses worth testing: *an objective using neighbor-set prediction (non-sequential) beats masked-gene reconstruction for niche-level tasks*.

## 8. Related work

[Nicheformer](./nicheformer.md), [scGPT-spatial](./scgpt-spatial.md).

## Resources

- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12806139/
