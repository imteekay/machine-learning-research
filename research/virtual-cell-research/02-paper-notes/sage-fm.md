# SAGE-FM: a lightweight, interpretable GCN foundation model for Visium

> Zhan, Xu, Zheng, Good & Gevaert. *SAGE-FM: A lightweight and interpretable spatial transcriptomics foundation model*. arXiv preprint 2601.15504 (Jan 2026). · Code: [dayenai/SAGE-FM](https://github.com/dayenai/SAGE-FM/tree/main)
>
> PDF not downloaded into `../papers/`.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling)
- **Status**: read (full text extracted from the PDF up to the start of Methods; Methods details, supplement and repo not read)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a graph convolutional network trained to predict masked genes of a central Visium spot from its 14 nearest neighbours **(paper)**.
- **Why it matters for the virtual cell**: it is a minimal, interpretable spatially conditioned gene-gene model with an in silico neighbour-perturbation test, a cheap proxy for niche-to-cell signalling.
- **Main claim**: small GCN embeddings beat MOFA and raw features on clustering and on annotation tasks, and reproduce the direction of ligand-receptor effects **(paper)**.

## 2. Problem it solves

Most FMs are non-spatial, and spatial ones are heavy and often evaluated only by reconstruction. The authors want a lightweight spatial model evaluated on biologically grounded tasks with sample-level splits that avoid leakage **(paper)**.

## 3. Method

- Input: 15-spot subgraph (central spot plus 14 nearest neighbours, radius about 500 um); node features are the 14,558-gene expression vector, edges encode distances **(paper)**.
- Objective: mask 20% or 30% of the central spot's genes, predict them with a masked MSE loss **(paper)**.
- Best model: 30% masking, five-layer GCN with hidden sizes 1024-512-512-512-1024, 126 epochs **(paper)**.
- In silico perturbation: set ligand expression in all 14 neighbours to the observed min or max, predict the central spot's receptor with receptors masked **(paper)**.

## 4. Data

416 human Visium samples from HEST1k, 15 organs, 981,797 spots and 14,558 genes; split by sample into 332/42/42 samples. Downstream: head-and-neck OSCC Visium with pathologist labels (8 train/validation and 4 test samples; 11 labels grouped to tumour/stroma/muscle) and glioblastoma Visium with deconvolution-derived subtype labels **(paper)**.

## 5. Evaluation and results

- Masked-gene recovery on test: RMSE 0.305 vs 0.465 without imputation, mean R2 0.256, median R2 0.291; mean gene-wise Pearson 0.457; 90.94% of genes significant at p < 0.05 **(paper)**.
- Clustering vs sample/tissue labels: higher ARI and lower Davies-Bouldin than MOFA and raw data; MOFA had slightly higher silhouette in tissue-level clustering **(paper)**.
- OSCC annotation: stated as 81% accuracy in the abstract; GNN embeddings outperform MOFA and raw features (p < 0.001) **(paper)**.
- Glioblastoma five-class: accuracy 0.603 vs MOFA 0.228 and raw ST 0.691; raw features beat the GNN **(paper)**.
- Perturbation: 18 of 23 positively correlated ligand-receptor pairs predicted upregulated; 2 of 2 negative pairs correct; known downstream genes had higher effect size than random genes in 7 of 10 replicates **(paper)**.
- Baselines: MOFA, raw expression, PCA-reduced raw. No spatial-smoothing baseline and no other FM (scGPT-spatial, Nicheformer, Novae) in the text I read.

## 6. Critical analysis

- Limitations (paper): single platform (Visium); no higher-resolution or multimodal data; broader tissues, species and diseases left for future work.
- Weaknesses I see (my take): (a) MOFA ignores spatial coordinates, so beating it does not show the GCN beats a spatially smoothed PCA; (b) the ligand-receptor "ground truth" is the same correlation structure the model was trained on, so agreement shows it learned co-expression, not causal signalling; (c) 18 of 23 is 78%, and with no null model for sign prediction (e.g. predict the sign of the global mean correlation) it is hard to read; (d) OSCC test is four samples; (e) R2 of about 0.26 means most variance is unexplained; (f) spot-level Visium mixes cell types, so "regulation" may be composition.
- What would change my mind: a neighbour-averaged-expression ridge baseline that matches the masked-gene R2 and the annotation scores; a sign-prediction null that scores near 18/23.

## 7. Relevance to my research

- How it relates to the [research proposal](../00-plan/proposals/research-proposal.md) hypotheses: a cheap test bed for whether spatial context adds predictive information about a spot's expression beyond its own other genes (the niche-conditioning premise of the spatial module).
- Hypotheses worth testing:
  1. Neighbour-mean ridge baseline: for HEST Visium samples, predict 30% masked genes from the spot's own remaining genes plus the mean of 14 neighbours with ridge. Falsified if it reaches within 0.02 R2 of the GCN (0.256) or beats it.
  2. Spatial context ablation: same GCN with neighbours shuffled across the tissue. Falsified if masked-gene R2 drops by less than 10% relative, meaning neighbours add little.
  3. Ligand-receptor null: predict receptor sign using the sign of the genome-wide mean ligand-to-gene correlation; falsified (model adds value) only if the GCN's 18/23 clearly exceeds the null.
  4. PCA(200) + spatial smoothing + k-means vs GCN embeddings on tissue-label ARI across held-out samples.

## 8. Related work

- Heavier spatial FMs: [stofm](stofm.md), [nicheformer](nicheformer.md), [novae](novae.md), [scgpt-spatial](scgpt-spatial.md).
- Generative spatial counterpart: [spatia](spatia.md).
- Evaluation cautions: [simple-models-beat-scfms](simple-models-beat-scfms.md), [harmonised-benchmarking-fms-sc-spatial](harmonised-benchmarking-fms-sc-spatial.md).

## Resources

- arXiv: https://arxiv.org/abs/2601.15504
- Code: https://github.com/dayenai/SAGE-FM/tree/main
- HEST1k: https://github.com/mahmoodlab/HEST

## Tested in E5.4

[E5.4](../04-experiments/spatial-and-tissue/E5.4-masked-spot-gcn-vs-smoothing/README.md): a masked-spot GCN with this objective equals neighbour-mean smoothing on Visium (+0.003) and is 0.030 below a tuned kernel smoother; the shuffled-graph control is at 0.
