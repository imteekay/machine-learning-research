# Tabula Sapiens (v1 and 2.0): multi-organ, same-donor human reference atlas

> Tabula Sapiens Consortium. *The Tabula Sapiens: a multiple-organ, single-cell transcriptomic atlas of humans*. Science 376(6594):eabl4896 (2022). DOI: 10.1126/science.abl4896. And *Tabula Sapiens 2.0* (Cell, 2026; preprint: bioRxiv 10.1101/2024.12.03.626516, "reveals transcription factor expression, senescence effects, and sex-specific features in cell types from 28 human organs and tissues").

Conventions: **(paper)** = stated in the source; **(my take)** = my own inference. **Both journal pages were blocked (403); this note rests on PubMed/PMC/search abstracts of v1 and the v2 preprint listing. Details beyond them were not read.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling)
- **Status**: skimmed (abstract-level)
- **Read on**: 2026-11-30

## Research summary

- **Context**: human single-cell atlases came from different donors and protocols per organ. **(paper)**
- **Gap**: a reference where many organs come from the *same* donors, so tissue differences are not confounded by donor. **(paper)**
- **Approach**: v1: ~500,000 cells from 24 tissues/organs in 15 donors (TSP1–TSP15), live cells, coordinated processing by droplet (10x) and plate (Smart-seq2) methods. v2: adds nine donors, four tissues, and doubles cells: >1.1M cells, 28 tissues, 24 donors (ages 22–74; 11 male, 13 female excluding reproductive organs), ~1.09M by droplet and ~43k by FACS plate. **(paper)**
- **Results**: >400 cell types characterized; shared T-cell clones across tissues; tissue-specific B-cell mutation rates; tissue-variable splicing within a person (v1). v2 adds TF expression, senescence and sex-specific features, plus an LLM web app over donor history. **(paper)**
- **Implications**: the cleanest available healthy "same donor, many tissues" corpus. **(my take)**

## 1. TL;DR

- **What**: a donor-matched multi-organ reference.
- **Why it matters for the virtual cell**: it separates tissue context from donor genetics. It supports "context-aware" evaluations (unseen tissue, same donor) and a clean healthy baseline for disease comparisons.
- **Main claim**: coordinated multi-tissue sampling from the same individuals enables cross-tissue biology. **(paper)**

## 2. Problem it solves

Donor-vs-tissue confounding in atlases.

## 3. Method

Multi-site tissue collection, shared processing, expert annotation by compartment. Details not read.

## 4. Data

v1 and v2 above, hosted on AWS and CELLxGENE. Add to [datasets](../03-data/datasets.md).

## 5. Evaluation and results

Biological characterization rather than model benchmarking. **(paper)**

## 6. Critical analysis

- Limitations: 15 (v1) to 24 (v2) donors is small for population variation; most cells from droplet protocols; deceased-donor tissues carry post-mortem and ischemia effects *(general knowledge, not read in the paper)*. **(my take)**
- Weaknesses I see: donor count limits donor-level generalization claims.
- What would change my mind: results holding on a second multi-donor cross-tissue atlas.

## 7. Relevance to my research

- Hypotheses worth testing: *a cell-type embedding trained on all tissues except one predicts held-out-tissue cell state of the same cell type in the same donor better than the same cell type from another donor* (separates tissue from donor effects; extends E1.1/E5.3).

## 8. Related work

[CELLxGENE Discover](./cellxgene-discover.md), [hECA v2.0](./heca-v2.md).

## Resources

- https://pubmed.ncbi.nlm.nih.gov/35549404/ · https://www.biorxiv.org/content/10.1101/2024.12.03.626516
