# Celcomen: spatial causal disentanglement of intra- and inter-cellular gene regulation, with in silico knockouts

> Megas S, Chen DG, Polanski K, Asadollahzadeh H, Eliasof M, Schönlieb C-B, Teichmann SA. *Celcomen: spatial causal disentanglement for single-cell and tissue perturbation modeling*. Nature Communications 17(1):4126 (2026; first published 2026-03-18; open access, CC BY). DOI [10.1038/s41467-026-69856-5](https://doi.org/10.1038/s41467-026-69856-5) · PMID 41851134 · [PMC13149852](https://pmc.ncbi.nlm.nih.gov/articles/PMC13149852/) · Code: the paper cites a "reproducibility GitHub" repository for its notebooks (URL not located in the text I read); the Virtual Cell Lab tracker lists [Teichlab/celcomen](https://github.com/Teichlab/celcomen). **Not inspected, not run.**
>
> This is the model the research table lists as "Causal Spatial Graph Model". That label comes from a figure caption in the tracker, not from the paper's title.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 5](../00-plan/roadmap.md) (spatial) and [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read, main text (Results, Discussion, and the Methods sections on theory, simulations, interferon knockout and in vivo validation), from the PMC XML. **Not read**: Supplementary Note 1 (the identifiability proofs), the supplementary figures, the Transparent Peer Review file, and the figures themselves (I used captions).
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a generative graph neural network (inference module CCE, generative module SCE, with a simulation tool called Simcomen) that fits gene-gene interaction matrices within a cell and between neighbouring cells in spatial transcriptomics, then predicts spatial counterfactuals by editing a gene's expression in chosen cells. **(paper)**
- **Why it matters for the virtual cell**: it is a tissue-level perturbation model that separates cell-intrinsic from cell-extrinsic regulation, and it is one of few spatial models with an in vivo CRISPR comparison. **(my take)**
- **Main claim**: identifiable causal structure, disentanglement of intra- and inter-cellular programs, and counterfactual predictions validated in vivo. **(paper)** The evidence for each is thinner than the wording (Section 6).

## Research summary

- **Context**: spatial atlases exist, but perturbation modeling of tissues is rare and often black-box. **(paper)**
- **Assumptions**: model-implied gene-gene correlations within a cell and between neighbouring cells match the empirical ones, and **causal sufficiency (no unobserved confounders)**. It estimates the *undirected* graphs underlying the causal model. **(paper)**
- **Results**: see Section 5.

## 3. Method

A global causal model for a tissue context (one per tissue or disease state); the distribution of spatial expression given the interaction matrices is learned by a generative GNN, then "prompted" with a perturbation (set one gene's expression in selected cells) to simulate the rest. **(paper)** I did not read the proofs.

## 4. Data

- **Simulations**: random ground-truth gene-gene interaction sets, data generated with the model's own generator SCE, recovered with CCE. **(paper)**
- **Human fetal spleen** spatial transcriptomics (sample-specific vs rest-of-samples models), **human glioblastoma Xenium** (single-cell resolution) plus a healthy-donor comparison, and **mouse lung tumor Visium data from Perturb-map (GSE193460)**, which includes Tgfbr2 and Jak2 knockout lesions. **(paper)** See [perturb-map](perturb-map.md).

## 5. Evaluation and results

- **Identifiability check**: self-consistency simulations show recovered interactions align with the generating ones (Fig. 1c); on spleen slides, models trained on one slide and on the rest give positively correlated interaction matrices, and the interferon pathway genes (IFNGR1/2, JAK1/2, STAT1, MX1) show strong interactions. **(paper)** The text gives no correlation values.
- **Disentanglement**: in glioblastoma, interactions involving genes with secreted or membrane GO annotations are assigned more to the inter-cellular term than those involving cytoplasmic genes (Mann-Whitney, n = 132,000 membrane, 120,960 secreted, 51,840 cytoplasmic interactions); localization was not given to the model. **(paper)**
- **Interferon knockout (glioblastoma)**: IFITM3 set to zero in one randomly chosen IFITM3-positive cell; the interferon signature drops in that cell and its neighbours, and pathway enrichment on affected genes is consistent with known interferon biology. **(paper)** This is a single cell and a qualitative case study.
- **In vivo comparison**: train on Perturb-map KP lesions (spots near perturbed regions removed), knock out Tgfbr2 (or Jak2) in one random positive spot per lesion, predict the transcriptome, and compare the predicted change with the observed Tgfbr2 (or Jak2) knockout lesion versus KP by Spearman correlation over the ranked DEGs (n = 377 DEGs for Tgfbr2); the null is the same correlation on shuffled rankings. The authors report significant positive correlations versus shuffled controls; the numeric correlations are in the figure, not in the text I read. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: observational data identify only the Markov equivalence class (the undirected graph plus partial collider information) unless perturbation data are added; at Visium resolution it separates intra-spot from inter-spot regulation, not intra- from inter-cellular.
- **Weaknesses I see (my take)**:
  - **Circular identifiability test.** Data generated by the model's own generator and recovered by its inference module show self-consistency, not that the structure is identifiable from real data. The paper's own Discussion says observational data identify only the undirected skeleton, which limits what "causal" and "counterfactual" mean here; the proofs were not read.
  - **No baselines.** The word "baseline" does not appear in the text. The in vivo comparison uses a shuffled-ranking null, which only tests that predictions correlate with observations, not that the model beats a mean-change, a generic-response or an expression-rank baseline.
  - **Selection.** The ranked DEGs come from the observed knockout lesion itself, and the comparison uses one random positive spot per lesion; how many lesions and the size of the correlations are not in the text I read.
  - **Causal sufficiency** is assumed, but the glioblastoma case itself involves unobserved intercellular signaling.
  - **Priority claim.** "First perturbation model of Virtual Tissues... benchmarked on in-vivo datasets" is the authors' claim and was not checked.
- **What would change my mind**: predicted vs observed knockout changes that beat a KP-mean or generic-response baseline across all lesions, and recovery of structure on simulated data from a generator that is not Celcomen's own.

## 7. Relevance to my research

- It is the spatial counterpart to the abstract-SCM tests in [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) and [cellens](cellens.md): a model counterfactual that needs independent outcomes to be believed. The Perturb-map knockout lesions are one such outcome and are already covered by [E5.2](../04-experiments/README.md). **(my take)**
- Hypothesis worth testing **(my take, untested)**: **H-a**, the Tgfbr2 and Jak2 predictions are matched by a baseline that predicts the observed KP-vs-neighbour expression change (no causal model). Null: Celcomen is better. Needs Perturb-map data and the model, not run.

## 8. Related work

[perturb-map](perturb-map.md), [spatialprop](spatialprop.md), [causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [cellens](cellens.md).

## Resources

- [Nature Communications](https://doi.org/10.1038/s41467-026-69856-5) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13149852/)
