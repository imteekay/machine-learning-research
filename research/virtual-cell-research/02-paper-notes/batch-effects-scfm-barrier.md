# Batch effects remain a fundamental barrier to universal embeddings in scFMs

> Wang L., Zhang C., Zhang S. *Batch Effects Remain a Fundamental Barrier to Universal Embeddings in Single-Cell Foundation Models*. bioRxiv (2025-12-22). DOI: 10.64898/2025.12.19.695371 (CC-BY-ND)

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the bioRxiv PDF (20 pages): main text and Methods up to the model descriptions. Supplementary figures/tables (S1–S16) were not available, so per-dataset scIB numbers are not known; the main text states findings mostly qualitatively.**

- **Roadmap phase(s)**: [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (main text; supplement not available; preprint)
- **Read on**: 2026-11-30

## Research summary

- **Context**: scFMs aim to give universal cell embeddings (a "cell universe"). Earlier benchmarks show scFMs underperform simple baselines in zero-shot batch correction, but treat batch correction as one downstream task. **(paper)**
- **Gap**: nobody tested batch-invariance as a prerequisite across many batch sources, nor asked whether the batch signal is separable. **(paper)**
- **Approach**: zero-shot embeddings from eight scFMs on datasets grouped by batch source (tissue, donor, disease, assay, RNA source, species), compared with PCA, Harmony, scVI and Scanorama; scIB aggregate score; logistic-regression probes for cell type and batch; a batch-centering fix; an analogy experiment with an LLM's multilingual sentence embeddings. **(paper)**
- **Results**: except scCello, scFMs consistently underperform Harmony and scVI on aggregated scIB and sometimes fall below PCA. For mild batch sources (tissue, disease) scFMs are comparable; the gap widens for assay and RNA-source batches. Probes predict cell type well from all embeddings but predict batch better from scFM embeddings than from PCA or integration methods. Per-batch mean-centering improves scIB for most models and datasets and lowers batch probe accuracy while keeping cell-type accuracy, but it does not close the gap and lowered scIB for scCello and on tissue/disease datasets (suggesting overcorrection). **(paper)**
- **Implications**: scFMs need explicit batch handling (input tokens, adversarial/invariance objectives, biological-prior supervision). **(paper)**

## 1. TL;DR

- **What**: a multi-scenario zero-shot batch-invariance evaluation of eight scFMs, with a probing analysis and a language-model analogy.
- **Why it matters for the virtual cell**: pretraining on tens of millions of cells does not make a backbone lab-invariant, so the Master's backbone needs a batch strategy, and any "context" signal is confounded with batch.
- **Main claim**: current scFMs have not removed batch effects and the signal persists in pretrained embeddings; post-hoc batch-centering is insufficient. **(paper)**

## 2. Problem it solves

Tests whether scale or the language-model analogy yields batch-invariant representations. In Qwen sentence embeddings, subtracting a per-language mean makes equivalent sentences cluster; the same subtraction (per-batch mean per cell type) on scFM embeddings only partly aligns cell types across batches. **(paper)**

## 3. Method

- Zero-shot embeddings from Geneformer (V2-316M), scGPT (human), scFoundation, GeneCompass, CellPLM, UCE, Nicheformer, scCello, default settings; baselines PCA (HVGs from scib), Harmony, Scanorama, scVI run through the scib package. **(paper)**
- Metrics: aggregated scIB score; logistic-regression probes for cell type and batch (5-fold CV; accuracy and macro-F1). **(paper)**
- Batch-centering: subtract each batch's mean embedding from its cells. **(paper)**
- Scale check: no relationship between model size or pretraining volume and batch-removal performance (Supp. Fig. S16, not viewed); scCello, small and supervised with cell-type labels, was the best scFM. **(paper)**

## 4. Data

All from CELLxGENE. Immune atlas restricted to donor D529 (85,588 cells, 10 tissues; batch = tissue); healthy human liver (42,660 pediatric cells, 9 donors; 26,372 adult cells, 7 donors; batch = donor); HLCA subsets for assay (Meyer_2019 10x 3' v2 vs Schiller_2020 Drop-seq), RNA source (Sun_2020 snRNA vs Meyer_2019 scRNA), disease (Thienpont_2018 lung cancers vs Meyer_2019 healthy); embryonic limb human vs mouse (species as batch, orthologs mapped). The immune and liver datasets were not in any scFM's pretraining data. Normalization: normalize_total 1e4 then log1p; cells with unknown type removed. **(paper)** Candidate for [datasets](../03-data/datasets.md) as a batch-source test bed.

## 5. Evaluation and results

See the research summary. Quantitative scIB values are in Fig. 2b and Supplementary Figs. S1–S15, which I could not view. Baselines are strong (PCA, Harmony, scVI). **(paper)**

## 6. Critical analysis

- Limitations (paper): the main text does not list explicit limitations.
- Weaknesses I see (my take): (a) the headline metric is aggregated scIB, which includes silhouette batch terms that are unreliable for nested batches ([silhouette shortcomings](./silhouette-shortcomings.md)); the probing analysis partly guards against that. (b) Batch probes on embeddings measure linear decodability, which is not the same as harm to downstream tasks. (c) Each batch scenario comes from one or two datasets (e.g. donor D529 only), so scenario-level claims are narrow. (d) Mean-centering needs batch labels at test time and assumes cell-type composition is similar across batches, so its "overcorrection" on tissue/disease datasets may reflect composition differences. (e) Preprint; scale argument rests on eight models that differ in many ways.
- What would change my mind: the gap persists under local-mixing batch metrics (CiLISI/kBET) and on held-out batches, and a composition-matched centering control.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): Phase 2 backbone choice. Always report batch metrics for zero-shot embeddings and a batch-centered variant; the batch tokens in [Nicheformer](./nicheformer.md) did not rescue it here.
- Hypotheses worth testing (extend [E2.1](../04-experiments/foundation-models/E2.1-mini-scgpt-vs-pca/README.md) and E2.5):
  - **H1**: per-batch mean-centering closes at least half of the batch-probe-accuracy gap between zero-shot scGPT/Geneformer embeddings and scVI on the HLCA assay-batch pair, but does not close it. Null: centering closes it fully or not at all.
  - **H2 (composition control)**: centering within cell type (using labels) recovers more cell-type alignment than global per-batch centering. Null: no difference, which would say composition is not the issue.
  - **H3**: batch-probe accuracy rises with the strength of the batch source in the order tissue < disease < assay < RNA source < species for scFM embeddings, but not for Harmony. Null: no ordering.

## 8. Related work

[Zero-shot scFM limitations](./zero-shot-scfm-limitations.md), [scPoli](./scpoli.md), [informed batch correction](./informed-batch-correction.md), [ontology-aware scFM benchmark](./scfm-benchmark-ontology-metrics.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2025.12.19.695371v1
