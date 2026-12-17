# SCMBench: benchmarking domain-specific and foundation models for single-cell multi-omics integration

> Wang Y., Fan Y., Wang X., Yu T., Zong Y., Liu X., Zhong G., Liu M., Li Q., Lee K. H., Dallakyan K., Hu Z., Qi Y., Huang J., Jia G., Yuan J., Chan T.-F., Gao X., King I., Li Y. *SCMBench: benchmarking domain-specific and foundation models for single-cell multi-omics data integration*. Nature Communications 17:5967 (2026). DOI: 10.1038/s41467-026-72570-x

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read from the open-access PDF (20 pages): abstract, intro, integration-accuracy and biomarker sections, the start of the batch-correction section, Discussion/limitations. I did not read the trajectory-inference section in detail, the Methods metric definitions, or any Supplementary material, and I did not read the exact adapter/PEFT results tables.**

- **Roadmap phase(s)**: [Phase 3](../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (main text, partly; supplement not read)
- **Read on**: 2026-11-30

## Research summary

- **Context**: many multi-omics integration tools exist, domain-specific (DMs) and foundation-model based (FMs); evaluation beyond cell-type accuracy is thin. **(paper)**
- **Gap**: a benchmark that includes FMs and goes beyond accuracy to biomarkers, regulatory elements, trajectories and quantified batch effects. **(paper)**
- **Approach**: 23 methods (19 DMs, 4 FMs: scGPT, UCE, Geneformer, scFoundation) with optimized hyperparameters, 6 real datasets plus a triple-omics dataset and 6 simulated datasets with graded batch effects (scMultiSim), 13 metrics in four groups. **(paper)**
- **Results**: FMs in zero-shot generally fall short of the best DMs; GLUE is the most reliable for paired data (overall score 0.599 across paired datasets, but not significantly better than scJoint), scJoint leads for unpaired data (also not significant per critical-difference diagrams). Adapter-based FM+scVI (e.g. scGPT-scVI) approaches GLUE at scVI-like cost. **(paper)**
- **Implications**: pick the method by goal (paired vs unpaired, biomarker vs batch correction); accuracy and batch correction trade off. **(paper)**

## 1. TL;DR

- **What**: a multi-omics (RNA+ATAC, plus methylation) integration benchmark with FMs, biological-fidelity metrics and simulated batch gradients.
- **Why it matters for the virtual cell**: it sets the integration bar to beat for the RNA+ATAC context input, and shows FM zero-shot embeddings are not that bar.
- **Main claim**: FMs fall short of state-of-the-art DMs for multi-omics integration; a lightweight adaptation (scVI adapter, fine-tuning, PEFT) narrows the gap. **(paper)**

## 2. Problem it solves

Method selection under different goals, and a test of whether FMs transfer to multi-omics. Notable design choice: ATAC peaks cannot be fed to FMs, so ATAC is converted to a gene-activity matrix with MAESTRO (distance-weighted peaks near TSSs), with BABEL-translated activity as an alternative; neither dominated across datasets (Supp. Figs. 16–17, not viewed). **(paper)**

## 3. Method

- Four metric groups, 13 metrics: integration accuracy (MAP, NMI, ASW, ARI; overall = mean of four); biomarker/bio-conservation (BM, DARs, Motifs, plus trajectory conservation TC); batch correction (iLISI, kBET, graph connectivity, batch-ASW). **(paper)**
- BM score: kNN classifier on the latent space, then Scanpy rank_genes_groups markers, consistency across methods by Jaccard index (JSI); also recall of CellMarker 2.0 markers for PBMC. DARs and enriched TF motifs (GimmeMotifs, top 100 DARs) scored by JSI the same way. **(paper)**
- Datasets with batches are split by batch for accuracy scoring; batch correction on batches downsized to 2,500 cells per batch for scalability. **(paper)**
- FM adaptations benchmarked as standalone methods: scVI adapter on FM embeddings, fine-tuning, parameter-efficient tuning. **(paper)**

## 4. Data

PBMC-10k (10x Multiome, 9,631 cells, human), Chen-2019 (mouse cortex SHARE-seq/snRNA+snATAC; ~9,190 cells), Ma-2020 (mouse skin, 32,231 cells, batches), Muto-2021 (human kidney, unpaired, batches), Yao-2021 (mouse MOp, unpaired; 69,727 RNA and 54,844 ATAC cells), a triple-omics mouse cortex set (RNA, ATAC, snmC-seq), and six scMultiSim simulations with graded batch effects. Cell numbers for datasets other than those quoted are read off a figure and approximate. **(paper)** For [datasets](../03-data/datasets.md): PBMC-10k Multiome is the standard RNA+ATAC test.

## 5. Evaluation and results

- Zero-shot FMs: UCE is the best on unpaired data, the only one able to process the mouse Yao-2021 set; zero-shot scGPT is competitive for NK-cell biomarkers, but fine-tuned scGPT is worse than zero-shot there (the authors suggest joint training with ATAC erodes RNA knowledge). **(paper)**
- scGPT pretrained weights gave no substantial benefit over training from scratch for this task; the scGPT blood model beat the whole-human one. **(paper)**
- Biomarkers: PCA is among the strongest (overall biomarker ranking led by bindSC, Seurat4, PCA, scJoint); Seurat4 best for DARs/motifs; Harmony top median JSI for NK and ENDO cells. Unpaired: no method exceeds 0.8 biomarker conservation. **(paper)**
- Batch correction: bindSC and LIGER highest batch scores but lower accuracy; Seurat4, scJoint, GLUE balanced; simulated gradients show a fundamental accuracy vs batch-removal trade-off. **(paper)**
- Triple-omics: all methods degrade relative to dual-omics; GLUE best. FMs excluded (methylation beta values do not match count-trained models). **(paper)**
- Baselines: PCA is included and is strong; no explicit "type-mean" style baseline.

## 6. Critical analysis

- Limitations (paper): mostly RNA+ATAC, other combinations untested; FM snapshot, with few FMs able to do multi-omics so zero-shot comparison is not fully fair; scalability limits (scMoMaT, MMD-MA, UnionCom out of memory on Ma-2020, Pamona over 24 h); more datasets would generalize better; ATAC FMs like GET work at cell-type level and could not be included.
- Weaknesses I see (my take): (a) the metric set still includes ASW and batch-ASW silhouette terms, which are unreliable under nested batches ([silhouette shortcomings](./silhouette-shortcomings.md)), and Ma-2020/Muto-2021 have nested batches; (b) rankings are often not statistically separable (critical-difference diagrams overlap), so "most reliable" claims are soft; (c) the BM/DAR/motif scores measure agreement between methods (JSI), not agreement with truth, except the CellMarker recall check; (d) hyperparameter optimization per method can favor flexible models.
- What would change my mind: baseline parity under held-out donors, and a truth-anchored biomarker score for all datasets rather than inter-method consensus.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): choose the Phase 3 integration baseline from GLUE/scJoint, then test the scFM variant; use the paper's biological-fidelity metric families rather than accuracy alone.
- Hypotheses worth testing:
  - **H1 (E3.2)**: on PBMC-10k Multiome, scGPT-scVI (FM embeddings through an scVI adapter) beats scVI-on-HVGs for rare cell types (under 2% of cells) only, and ties otherwise. Null: no rare-type advantage.
  - **H2**: marker-gene JSI between integration methods is high (above 0.8) for well-separated types (NK) but, scored against CellMarker 2.0 recall, the consensus method is not the best; i.e. consensus is not truth. Null: consensus rank equals recall rank.
  - **H3**: on the scMultiSim batch gradient, ranking changes when Batch ASW is replaced by CiLISI. Null: ranking identical.

## 8. Related work

[Multitask benchmarking](./multitask-multimodal-benchmark.md), [scTranslation](./sctranslation-benchmark.md), [scIB-E](./scib-e-intra-celltype-conservation.md), [silhouette shortcomings](./silhouette-shortcomings.md).

## Resources

- https://www.nature.com/articles/s41467-026-72570-x
