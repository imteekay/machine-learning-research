# Metric mirages / drifting islands: embedding metrics can be gamed

> Wang H, Leskovec J, Regev A. *Limitations of cell embedding metrics assessed using drifting islands*, Nature Biotechnology (2025), DOI [10.1038/s41587-025-02702-z](https://www.nature.com/articles/s41587-025-02702-z); preprint *Metric Mirages in Cell Embeddings*, bioRxiv (2024), DOI [10.1101/2024.04.02.587824](https://www.biorxiv.org/content/10.1101/2024.04.02.587824v1) · Code: [genentech/islander](https://github.com/genentech/islander), `pip install scgraph-eval`

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (published Brief Communication, full text incl. Methods from the author PDF; Extended Data tables and Supplementary Information were not in the PDF text and were not read)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: Islander, a three-layer perceptron (hidden sizes 128 and 16, 16-d embedding) trained with cross-entropy and mixup directly on cell-type labels, tops all 12 scIB metrics on 11 atlases while producing biologically distorted "islands". The paper then proposes scGraph, a metric on cell-type relationship graphs. **(paper)**
- **Why it matters for the virtual cell**: scIB-style leaderboards for integration and scFM zero-shot embeddings can be won by label-supervised models that erase between-type structure and within-type continua. **(my take)**
- **Main claim**: current gold-standard metrics (label coherence plus batch mixing within clusters) are incomplete, and scGraph (agreement of cell-type neighborhood structure with a batch-consensus reference) flags the artifact. scGraph and scIB are complementary, not interchangeable. **(paper)**

## Research summary

- **Context (already known)**: embeddings are evaluated by scIB (bio-conservation by labels, batch mixing), and integration and foundation-model benchmarks rank methods with it. **(paper)**
- **Gap (not known)**: whether a top score means preserved biological structure. **(paper)**
- **Hypothesis**: a label-supervised model can top the metrics while destroying structure not encoded in the finest labels. **(paper)**
- **Approach**: train Islander per atlas (all cells used for training, "to maximize overfitting"), compare against 13 baselines (PCA, UMAP, tSNE, Harmony, Scanorama, BBKNN, fastMNN, scVI, scANVI, scGen, scPoli, Geneformer, scGPT) and the original authors' integration; then design scGraph. **(paper)**
- **Results**: Islander is first on all 12 scIB metrics across the 11 atlases (3,510,450 cells total). On the fetal-lung atlas its fibroblast subtypes become separate islands, the developmental-week continuum is lost, and across three runs with similar overall scores the five nearest-neighbor clusters of "airway fibroblast" change, involving up to 14 distinct cell types. Re-scored against coarser author annotations, Islander's overall score falls to 0.523, below PCA (0.557) and scVI (0.701). **(paper)**
- **Implications**: report a structure-preserving metric next to scIB; use relative, not absolute, scGraph values. **(paper)**

## 2. Problem it solves

scIB bio-conservation rewards the most granular label partition, so an embedding can reach a perfect score while its relationships between types are arbitrary (it drifts between runs, especially for small subsets). **(paper)**

## 3. Method

- Islander: 3-layer MLP; first hidden layer ReLU plus batch norm; embedding is the last hidden layer; softmax output; minibatches of 256; Adam lr 0.001, 10 epochs, cosine annealing. Variants with supervised contrastive loss (SCL) and triplet loss (Tri) also reach high scIB; SCL gave problematic embeddings detectable by scGraph, Tri gave a more valid space. **(paper)**
- scGraph: (1) embedding graph: normalized Euclidean distances between cell-type centroids (5% outlier cells trimmed on each side before centroids). (2) Reference graph: the same graphs computed per batch from PCA loadings, averaged into a consensus (no batch needs to contain all types). (3) Score: per cell type, a weighted Pearson correlation between its row in the embedding graph and in the reference, weights inversely proportional to distance (more emphasis on near neighbors); final score is the mean over types, in [-1, 1]. **(paper)**
- Reading the score: differences of 0.05–0.1 can signal real improvements or artifacts; there is no universal threshold; where inter-batch variation is purely technical scIB's mixing is more appropriate, where it is biological (e.g. developmental stages as batches) scGraph is more informative. **(paper)**

## 4. Data

11 human atlases (brain, breast, eye, fetal gut, heart, fetal lung (donor and organoid), COVID lung, pancreas, skin, etc.; full list in Extended Data Table 1, not read). Uniform preprocessing: filter cells with fewer than 1,000 reads or 500 genes, genes in fewer than 5 cells; normalize to 10,000 then log1p; top 1,000 HVGs; scGPT and Geneformer used the largest pretrained weights, zero-shot and fine-tuned embeddings. **(paper)** No new dataset for [datasets](../03-data/datasets.md).

## 5. Evaluation and results

- Metrics: the 12 scIB metrics via scib-metrics (isolated labels, Leiden NMI/ARI, k-means NMI/ARI, silhouette label and batch, iLISI, cLISI, graph connectivity, PCR) plus scGraph. **(paper)**
- On the fetal lung atlas, scGraph is highest for BBKNN (the authors' own method); PCA and the authors' annotation do best at capturing developmental trajectories; scIB favored Islander, scGen and scANVI. Per-atlas scGraph numbers are in Extended Data tables I did not read.
- Code README (genentech/islander), benchmark Rank-PCA / Corr-PCA / Corr-Weights: Geneformer 0.610 / 0.799 / 0.498; Harmony 0.670 / 0.924 / 0.678; Harmony_hvg 0.709 / 0.941 / 0.724; Islander 0.292 / 0.847 / 0.160. Corr-Weights is the headline scGraph score. **(code)**
- **Correction to my earlier version**: the "Islander lowest on scGraph in 7 of 11 atlases" figure from the earlier note was not found in the paper text I read (the published text shows scGraph for the fetal lung atlas in Fig. 1i). Treat "7 of 11" as unverified.

## 6. Critical analysis

- Limitations (paper): scGraph favors higher-dimensional embeddings (PCA over PCA-derived UMAP); it works at cell-type-centroid level, not single-cell; its reference is built from PCA loadings, so it may favor PCA-like embeddings or those resembling the authors' annotation; assumes functionally similar cells are proximal; needs harmonized annotations; Euclidean distance assumption shared with scIB.
- Weaknesses I see (my take): the reference is data-derived and PCA-based, so scGraph measures agreement with a linear reference, not biological truth. Ontology-based references address this ([Wu et al., ontology-aware scGraph-OntoRWR](./scfm-benchmark-ontology-metrics.md)). The "Islander is a touchstone" argument shows scIB is saturable, but not that scGraph is not (the authors only argue it is "more challenging" to game). Islander trained on all cells with no holdout, so it is an upper-bound adversary, not a realistic method.
- What would change my mind: evidence that scGraph rankings predict downstream utility (e.g. label transfer to a held-out study, perturbation transfer) better than scIB rankings.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: Evaluation Science track. Any "context helps" claim judged by embedding metrics needs a metric that cannot be gamed by supervision.
- Hypotheses worth testing:
  - **E1.1 add-on**: report scGraph next to scIB. H: scANVI/scPoli (label-using) rank higher than scVI on scIB but not on scGraph on a dataset where batches are developmental stages or donors with biology. Null: both rank the same.
  - **E2.1 add-on**: H: an Islander-style 3-layer MLP trained on coarse labels (no holdout) beats every zero-shot scFM on scIB bio-conservation (saturation check). Null: the scFMs still win.
  - **Disease-signal check (E1.1)**: H: within-cell-type variance of an IFN-response score is lower in the Islander embedding than in PCA (islands erase disease gradients). Null: it is preserved.
  - **Run-stability**: H: across 3 seeds, the nearest-neighbor type sets of the smallest 5 cell types change more for Islander than for scVI (Jaccard), even when scIB overall differs by under 0.02. Null: equal stability.

## 8. Related work

scIB (Luecken 2022), [silhouette shortcomings](./silhouette-shortcomings.md), [scIB-E](./scib-e-intra-celltype-conservation.md), [ontology-aware scFM benchmark](./scfm-benchmark-ontology-metrics.md), [simple models vs scFMs](./simple-models-beat-scfms.md), [context-dependent utility](./scfm-context-dependent-utility.md).

## Resources

- Code: https://github.com/genentech/islander · scGraph toolkit: https://pypi.org/project/scgraph-eval/
- Author PDF: https://cs.stanford.edu/people/jure/pubs/cell-embedding-metrics-natbiotech25.pdf
