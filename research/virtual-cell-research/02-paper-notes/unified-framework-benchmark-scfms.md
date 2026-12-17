# Unified framework for deploying and benchmarking single-cell foundation models

> Hou, Yang, Ma, Wang & Zhou. *A unified framework enables accessible deployment and comprehensive benchmarking of single-cell foundation models*. bioRxiv (2026). PMC12803055 · DOI: 10.64898/2026.01.06.698060 · Code: not found in the text I read
>
> PDF not downloaded into `../papers/`.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: skimmed (PMC was blocked by a verification page; I read the bioRxiv full text through a summarising fetch, first ~100k of ~138k characters, so numbers below are as relayed and not checked against tables)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a Nextflow-based, containerised (Docker/Singularity) framework with an AnnData-in, AnnData-with-embeddings-out interface, used to benchmark 13 scFMs plus an HVG+PCA baseline on over 50 datasets **(paper)**.
- **Why it matters for the virtual cell**: reproducible, one-command evaluation of many FMs removes the engineering barrier that makes comparisons unfair, and it includes PCA as a first-class baseline.
- **Main claim**: PCA ranked second overall in zero-shot; no model beat PCA on spatial data; no model beat the additive baseline for perturbation; fine-tuning accuracy saturates (about 98%) even for HVG+PCA **(paper)**.

## 2. Problem it solves

Running scFMs is hard (inconsistent code, dependencies, missing fine-tuning pipelines), so benchmarks are small or irreproducible **(paper)**. The framework standardises execution, versions and parameters.

## 3. Method

- Nextflow DAG; each model in its own container; software versions and parameters recorded **(paper)**.
- Models: CELLama, CellFM, CellPLM, Geneformer, GenePT-w, LangCell, scBERT, scCello, scFoundation, scGPT, SCimilarity, scPRINT, UCE; baseline 2,000 HVGs then 50-d PCA **(paper)**.
- Settings: zero-shot, few-shot (5-way 1-shot and 5-shot prototypical learning), fine-tuning **(paper)**.
- Several released implementations needed bug fixes or wrappers (CellFM, scCello, scPRINT, scBERT, scFoundation); CellFM restricted to its encoder **(paper)**.

## 4. Data

- Zero-shot clustering: 13 datasets (six newly published); trajectory inference: 9 datasets (Slingshot, Dynverse); spatial clustering: spatialLIBD (12), HER2ST (8), mouse hypothalamus MERFISH (5) **(paper)**.
- Few-shot: six new datasets plus cell-state and tumour-microenvironment tasks; fine-tuning: annotation on six new datasets, perturbation on Norman double-perturbation and Replogle K562 **(paper)**.
- No new dataset to log; the "newly published" sets should be listed in [datasets](../03-data/datasets.md) if I reuse them.

## 5. Evaluation and results

- Metrics: ARI, NMI, HOM, COM, FMI, ASW, Acc@kNN, cLISI; batch mixing iLISI, kBET, BRAS, graph connectivity; spatial Moran's I, Geary's C, PAS, CHAOS; perturbation L2 and Pearson **(paper)**.
- Zero-shot: SCimilarity top performer, PCA second; scGPT and Geneformer did not consistently beat PCA **(paper)**.
- Trajectory: on a tree-structured mesoderm dataset PCA 0.95 neighbourhood preservation vs 0.72 for scFoundation; scFoundation best aggregate **(paper)**.
- Few-shot: embeddings help most at 1-shot; at 5-shot raw expression is competitive; only UCE, SCimilarity, scFoundation, scGPT and LangCell consistently beat it **(paper)**.
- Fine-tuning: most models about 98% or higher, HVG+PCA similar, CellFM 81% **(paper)**.
- Perturbation: none beat additive; after the authors' corrections several are comparable **(paper)**.
- Baselines are strong (PCA, additive, raw expression), which is the main strength.

## 6. Critical analysis

- Limitations (paper): poor transfer of scRNA-pretrained models to spatial; model code needed fixes so results partly reflect the authors' wrappers; task-agnostic probes built where fine-tuning was missing, which may understate some models.
- Weaknesses I see (my take): the manuscript text I saw has unresolved "Fig. ??" references and placeholders in the runtime methods, so it reads as an early draft; I did not find a repository for the framework itself; wrapper-induced differences cannot be separated from model quality; "PCA second" depends on metric aggregation choices.
- What would change my mind: a public repo with per-model unit tests reproducing each model's original paper numbers (this would show the wrappers are faithful); rank robustness under different aggregation rules.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: gives a template for the evaluation harness I need (containerised, AnnData interface) and independent evidence that FM embeddings add little over PCA in several regimes.
- Hypotheses worth testing:
  1. On the public Norman data, after replicating the additive baseline, no FM (scGPT, Geneformer, UCE embeddings through a shared GEARS head) beats it on Pearson Delta DE by more than 0.03. Falsified otherwise.
  2. In 5-shot annotation on PBMC and Tabula Sapiens subsets, raw log-expression logistic regression is within 1 point of macro F1 of UCE and scGPT embeddings. Falsified if the gap exceeds 3 points.
  3. The "no FM beats PCA on spatial" result holds for Visium DLPFC (spatialLIBD): PCA + Leiden vs scGPT-spatial and Nicheformer embeddings, ARI difference under 0.05.

## 8. Related work

- [zero-shot-scfm-limitations](zero-shot-scfm-limitations.md), [simple-models-beat-scfms](simple-models-beat-scfms.md), [perteval-scfm](perteval-scfm.md): same conclusion that simple baselines hold up.
- [harmonised-benchmarking-fms-sc-spatial](harmonised-benchmarking-fms-sc-spatial.md): overlapping panel on spatial and Perturb-seq, but without PCA or additive baselines.
- Spatial FM context: [stofm](stofm.md).

## Resources

- bioRxiv: https://www.biorxiv.org/content/10.64898/2026.01.06.698060v1
- PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12803055/
