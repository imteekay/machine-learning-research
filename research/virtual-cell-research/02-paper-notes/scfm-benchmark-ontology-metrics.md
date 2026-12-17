# Biology-driven scFM benchmark with cell-ontology-informed metrics (scGraph-OntoRWR, LCAD, ROGI)

> Wu J., Ye Q., Wang Y., Hu R., Zhu Y., Yin M., Wang T., Wang J., Hsieh C.-Y., Hou T. *Biology-driven insights into the power of single-cell foundation models*. Genome Biology 26:334 (2025). DOI: 10.1186/s13059-025-03781-6 (open access; PMC12492631)

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the Europe PMC full-text XML (about 123,000 characters of paragraphs). Equations were LaTeX in the source and were read as text; figures, supplementary tables (S1–S24, Table S4) were not available, so most per-model numbers are unknown.**

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Phase 1](../00-plan/roadmap.md#phase-1-single-cell-data-and-tooling), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (main text; supplement and figures not seen)
- **Read on**: 2026-11-30

## Research summary

- **Context**: earlier benchmarks mostly show scFMs not beating simple baselines. **(paper)**
- **Gap**: how to assess biological relevance of zero-shot scFM embeddings, when to pick an scFM over a simpler model, and whether any scFM wins everywhere. **(paper)**
- **Approach**: six scFMs (Geneformer, scGPT, UCE, scFoundation, LangCell, scCello), frozen, against HVG, Seurat, Harmony, scVI; two gene-level and four cell-level tasks (batch integration on five datasets, cell-type annotation in three scenarios, cancer-cell identification across seven cancer types, drug-sensitivity prediction for four drugs); 12 metrics from unsupervised, supervised and knowledge-based families, including three ontology-informed metrics: scGraph-OntoRWR, LCAD and an ROGI extension. **(paper)**
- **Results**: scFMs are robust and versatile but no scFM wins everywhere; simpler models adapt better to a specific dataset under resource limits; scIB does not separate scFMs from HVG/scVI, but ontology metrics do reorder them. **(paper)**
- **Implications**: model selection depends on dataset size, task, interpretability and compute; evaluation should combine unsupervised and prior-knowledge metrics. **(paper)**

## 1. TL;DR

- **What**: a benchmark whose main contribution is a metric family that scores embeddings against the Cell Ontology.
- **Why it matters for the virtual cell**: gives a dataset-independent reference geometry for "are related cell types close", answering the "reference graph is built from the data" weakness of scGraph.
- **Main claim**: ontology-aware metrics reveal differences scIB hides (HVG looks strong under scGraph-PCA but only moderate under scGraph-OntoRWR) and correlate better with downstream utility than scIB or scGraph-PCA. **(paper)**

## 2. Problem it solves

scGraph's reference graph is dataset-dependent, null-heavy and asymmetric because cell-type composition varies across batches. By zooming into Tabula Sapiens UMAPs the authors find HVG places breast and cardiac fibroblasts too far apart, which scGraph-PCA still rewards. **(paper)**

## 3. Method

- scGraph-OntoRWR: (1) embedding graph G_e from cell-type distances in the scFM space; (2) reference graph G_r built from the Cell Ontology (2016 version, over 2,700 types) with "is_a" edges weighted by text similarity from the LangCell text encoder, then a random walk with restart to get pairwise distances; (3) score = mean over cell types of corr(G_e[i], G_r[i]). A case study shows OntoRWR distance rises monotonically with DAG distance while PCA distance contradicts it (liver dendritic cell). **(paper)**
- LCAD (lowest common ancestor distance): ontology distance between true and predicted labels, a severity-of-error measure; Accuracy (non-leaf) scores cells whose coarse labels were excluded from training. Follows the OnClass annotation protocol. **(paper)**
- ROGI (roughness index): extended to single cells; roughness of the property landscape over an embedding as a model-free predictor of downstream performance. **(paper)**
- Ranking: non-dominated sorting across metrics, which avoids choosing aggregation weights. **(paper)**
- Leakage control: AIDA v2 (released April 2025, after all scFMs) as an independent test; drug sensitivity chosen because drugs are absent from pretraining. **(paper)**

## 4. Data

Integration: Pancreas, Immune (human), HLCA core, Tabula Sapiens (24 tissues, 15 donors), AIDA v2; 16,000 to 585,000 cells. Annotation: HLCA (37 types), Tabula Sapiens (120), AIDA v2 (22); cross-dataset test with 14 shared types. Clinical: seven cancer types for cancer-cell identification, four drugs for sensitivity (SCAD baseline from the scFoundation protocol). **(paper)** For [datasets](../03-data/datasets.md): AIDA v2 as a leakage-free test set.

## 5. Evaluation and results

- Batch integration: under scIB metrics (NMI/ASW/ARI and ASW-batch/graph connectivity), scFMs do not beat HVG and scVI; scGPT best on batch correction (binned expression), scCello best on bio-conservation. Under scGraph-OntoRWR the gaps among scFMs widen; UCE best, then scFoundation and LangCell; LangCell and scCello best on AIDA v2 by class-specific scores. **(paper)**
- Metric orthogonality: rankings from scIB, scGraph-PCA and scGraph-OntoRWR have low inter-correlation; scGraph-OntoRWR rankings have the highest average correlation with rankings on other tasks. Ontology-aware classification metrics correlate more strongly with cross-dataset performance than standard accuracy/F1. **(paper)** (Spearman values are in Supp. Fig. S24, not seen.)
- Annotation: scCello best on ontology-aware metrics (consistent with ontology-graph pretraining); UCE and scFoundation best on standard metrics but degrade more on coarse labels; novel-cell-type detection: UCE best AUROC/AUPRC for unseen ratios from 10 to 90%. **(paper)**
- Clinical: ROGI vs AUROC on cancer-cell identification has r = -0.83 (aggregated over 4 tissues); drug sensitivity: scFoundation AUROC 0.755/AUPRC 0.753, scGPT 0.737/0.732, all scFMs above the raw baseline. **(paper)**
- Ensembling the six scFMs in pairs (logit sum) improved a general-to-tissue-specific transfer in all pairs except those with scCello; overall rank: scFoundation and UCE top. **(paper)**
- Baselines: HVG, Seurat, Harmony, scVI; strong, though no PCA-only or MLP-on-HVG head baseline for the annotation tasks is described in what I read.

## 6. Critical analysis

- Limitations (paper): scFMs need heavy compute; zero-shot embeddings degrade under distribution shift; simple pretraining tasks; fixed gene vocabularies limit cross-species use; UCE's protein-based representation misses ncRNAs; ranking varies by metric, dataset, task.
- Weaknesses I see (my take): (a) the OntoRWR reference uses a LangCell text encoder, and LangCell is one of the benchmarked models, so a circularity risk exists; (b) models pretrained with ontology supervision (scCello) are favored by ontology metrics by construction, as the authors partly note; (c) the Cell Ontology encodes naming/lineage relations, not transcriptional or functional similarity, so "biologically plausible" here means "ontology-consistent"; (d) the claim that OntoRWR is the "more reliable indicator of utility" rests on correlations over only six models; (e) ROGI-vs-AUROC r = -0.83 is over four tissues, so it is based on very few points.
- What would change my mind: OntoRWR rankings that remain stable when the text encoder is swapped (e.g. a non-LangCell encoder) and when scCello is dropped from the model set.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): Phase 2 backbone selection and the Evaluation Science track. A frozen-embedding, ontology-aware evaluation is cheap and does not need fine-tuning.
- Hypotheses worth testing:
  - **H1 (E2.1)**: on HLCA, PCA of 2,000 HVGs ranks within the top 2 of 5 methods on scIB but below scVI and a pretrained scFM on scGraph-OntoRWR. Null: the same order on both.
  - **H2**: the LCAD of a kNN classifier on frozen embeddings correlates with cross-dataset label-transfer accuracy (HLCA to Tabula Sapiens subset) at Spearman above 0.7 across at least 6 embeddings, higher than accuracy does. Null: no gain over accuracy.
  - **H3 (circularity)**: recomputing OntoRWR with a different text encoder (e.g. a generic sentence encoder) changes the order of scFMs by more than one rank place. If so, report both.

## 8. Related work

[Drifting islands (scGraph)](./drifting-islands-embedding-metrics.md), [scIB-E](./scib-e-intra-celltype-conservation.md), [zero-shot scFM limitations](./zero-shot-scfm-limitations.md), [unified benchmark of scFMs](./unified-framework-benchmark-scfms.md), [harmonised benchmarking of FMs](./harmonised-benchmarking-fms-sc-spatial.md), [batch effects in scFMs](./batch-effects-scfm-barrier.md).

## Resources

- https://link.springer.com/article/10.1186/s13059-025-03781-6 · https://pmc.ncbi.nlm.nih.gov/articles/PMC12492631/
