# SAFFRON: evaluating the ability of spatial transcriptomics foundation models to learn multi-scale spatial variation

> Handa D., Martin-Linares C., Stein-O'Brien G., Ling J., Chitra U. *Evaluating the ability of spatial transcriptomics foundation models to learn multi-scale spatial variation* (framework name: SAFFRON). bioRxiv 2026.08.01.742217 (posted 2026-08-06, preprint, not peer reviewed). DOI: 10.64898/2026.08.01.742217

Conventions: **(paper)** = stated in the paper; **(my take)** = my own inference. **Read through the fetch tool's extraction of the full text (about 100,000 characters, last ~1,000 not read; figures and appendix tables not seen as images). Numbers below are those the extraction quoted; I could not cross-check them against the PDF. This replaces the earlier placeholder note, which had no content.**

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling), [Phase 2](../00-plan/roadmap.md#phase-2-single-cell-foundation-models) (SAE interpretability), [Evaluation Science](../00-plan/roadmap.md#evaluation-science)
- **Status**: read (full text via fetch-tool extraction; PDF not parsed locally)
- **Read on**: 2026-11-30

## Research summary

- **Context**: spatial transcriptomics foundation models (SFMs) such as Nicheformer, scGPT-spatial, Novae and SpatialFusion are claimed to capture spatial context. **(paper)**
- **Gap**: whether their embeddings encode known multi-scale spatial variation in expression (global gradients, local microenvironment effects), and compared with non-FM baselines. **(paper)**
- **Approach**: train a Matryoshka sparse autoencoder (BatchTopK) on each SFM's dense embeddings, then test which SAE features correlate with reference spatial quantities (max |Spearman|) and how few features reconstruct a reference axis (orthogonal matching pursuit with cross-validated R2). **(paper)**
- **Results**: Novae learns global gradients better than baselines (median |rho| 0.72 vs 0.39 for a gene-expression SAE; other SFMs below 0.50). No SFM beats baselines on local microenvironment variation in two Alzheimer's datasets. **(paper)**
- **Implications**: current SFMs do not systematically learn multi-scale spatial variation. **(paper)**

## 1. TL;DR

- **What**: an SAE-based evaluation protocol (SAFFRON) that scores spatial FMs by whether sparse features track known spatial axes.
- **Why it matters for the virtual cell**: the PhD hypothesis needs spatially aware models; this is a direct test of whether current ones are, and a methodology for "concept validity" of SAE features with an external ground truth.
- **Main claim**: only Novae beats baselines, and only for global gradients; local microenvironment patterns are not learned better than by PCA or a gene-expression SAE. **(paper)**

## 2. Problem it solves

Zero-shot or downstream accuracy does not show whether an SFM encodes spatial structure rather than cell identity. Probing for specific, quantifiable spatial axes, in a sparse basis where a feature can be read off, gives a test that can fail. **(paper)**

## 3. Method

- Models: Nicheformer, scGPT-Spatial, Novae (train-from-scratch, fine-tuned, zero-shot), SpatialFusion (RNA-only, H&E-only, both; zero-shot and fine-tuned); single-cell FMs Geneformer and scGPT; baselines PCA and an SAE trained directly on gene expression. **(paper)**
- SAE: Matryoshka SAE with BatchTopK sparsity, dictionary size M = 4d chosen by ablation on a STARmap brain dataset, 100 epochs, Adam lr 1e-3, batch 512, scales m/4, m/2, m, roughly 6% active features. **(paper)**
- Metrics: max |Spearman| between any feature and the reference; OMP R2; ablation metrics (reconstruction R2, dead-latent fraction, cell-type probing accuracy, Gini selectivity, Moran's I, feature absorption). **(paper)**

## 4. Data

Nine spatial datasets. Global gradients (7): reference is a 1-D axis, usually GASTON-inferred "isodepth" (e.g. cortical depth, colorectal tumor core-to-stroma axis; one GI tract dataset has a supplied coordinate). Local microenvironment (2 Alzheimer's datasets, STARmap and MERFISH): three cell-level references, DAM score (mean of 26 disease-associated microglia genes), local microglial density within 100 um, and distance to the nearest amyloid-beta plaque. **(paper)** For [datasets](../03-data/datasets.md): Alzheimer's STARmap/MERFISH plaque sets are a good local-variation test.

## 5. Evaluation and results

- Global: Novae median |rho| 0.72; gene-SAE baseline 0.39; other SFMs under 0.50; SpatialFusion RNA+H&E 0.48 (0.50 fine-tuned). Two Novae features reconstruct the tumor axis with R2 above 0.8; zero-shot Novae reaches R2 0.89 using all 256 features. **(paper)**
- Local: PCA median |rho| for DAM score 0.61, gene-SAE 0.58; Geneformer beats spatial FMs on this metric; microglial density correlations low for all (0.11 to 0.21); plaque distance: Novae fine-tuned 0.33 vs PCA 0.23 and gene-SAE 0.25, but visual inspection shows that feature did not capture the plaque gradient. **(paper)**
- Baselines are strong and appropriate (PCA, gene-expression SAE). A coordinate-shuffle control is not in what I read.

## 6. Critical analysis

- Limitations (paper): the extraction contained no explicit limitations section.
- Weaknesses I see (my take): (a) the global reference axis comes from GASTON, so a model is graded on agreement with another model's output; (b) only two local datasets and one tumor sample for the tumor-axis example; (c) correlation with a reference is association, not proof that the model encodes the biology, and with max over a dictionary of thousands of features, the max |rho| is inflated relative to a single PCA component, so the selection effect favors larger dictionaries (the baselines get a dictionary of similar size, which is a partial control, not a null distribution); (d) the attribution of Novae's win to explicit spatial-domain modeling is a hypothesis; (e) the extraction flagged a possible inconsistency between the dictionary size sweep (M in {4d, 8d, 16d}) and the Appendix B setting (m=1,024 for 512- and 768-d embeddings, about 1.3d); I did not verify it in the PDF.
- What would change my mind: a permutation null for max |rho| (shuffled spatial coordinates or shuffled references) and a replication of the local result on a third tissue.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md): E5.1 (niche context) needs a negative control, and this paper supplies a metric plus a clear "baseline wins" outcome to expect. Cross-link to [SAEs on scFMs](./scfm-sparse-autoencoders.md), which asks the same concept-validity question for regulation.
- Hypotheses worth testing:
  - **H1 (E5.1 control)**: Novae embeddings with spatial coordinates (graph edges) permuted within tissue lose most of their global-gradient |rho| (drop above 0.3), while the gene-SAE baseline does not change. Null: the drop is under 0.1, i.e. Novae's gradient signal is expression-driven.
  - **H2 (selection-effect null)**: max |rho| of the SAE feature set against a randomly permuted DAM score is within 0.1 of the observed value for Nicheformer and scGPT-Spatial. If so, their local results are not distinguishable from noise.
  - **H3**: adding a plain kNN-neighborhood-mean expression baseline (average expression of the 10 nearest cells) beats every SFM on distance-to-plaque |rho|. Null: SFMs win.

## 8. Related work

[Nicheformer](./nicheformer.md), [Novae](./novae.md), [scGPT-spatial](./scgpt-spatial.md), [SAEs on scFMs](./scfm-sparse-autoencoders.md), [spatial reusability report](./sc-to-spatial-ssl-reusability.md), [SVG benchmark](./svg-benchmark-spatially-variable-genes.md).

## Resources

- https://www.biorxiv.org/content/10.64898/2026.08.01.742217v1
