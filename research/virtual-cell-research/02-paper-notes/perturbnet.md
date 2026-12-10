# PerturbNet: conditional invertible networks map perturbation embeddings to single-cell state distributions

> Yu H, Qian W, Song Y, Welch JD. *PerturbNet predicts single-cell responses to unseen chemical and genetic perturbations*. Molecular Systems Biology 21(8):960-982 (2025; online 2025-07-10; open access, CC BY). DOI [10.1038/s44320-025-00131-3](https://doi.org/10.1038/s44320-025-00131-3) · PMID 40640612 · [PMC12322087](https://pmc.ncbi.nlm.nih.gov/articles/PMC12322087/) · Code: [welch-lab/PerturbNet](https://github.com/welch-lab/PerturbNet) (named in the paper's software table; **not inspected, not run**); processed data and weights on Hugging Face per the Data availability statement.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read. Full text of the article read from the PMC XML (Introduction, Results, Discussion, Methods headings and the results tables 2 to 4). **Not read**: the Appendix (Supplementary Information, including A.6 on interpretation), Table 5, the figures themselves, and the integrated-gradients and GATA1 analysis in detail.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a three-module model: a perturbation encoder (ChemicalVAE on SMILES, GenotypeVAE on Gene Ontology annotations, or ESM embeddings of protein sequences), a cell-state VAE (ZINB likelihood on raw counts), and a conditional invertible neural network (cINN) that translates perturbation representations into the distribution of cell-state representations. **(paper)**
- **Why it matters for the virtual cell**: it handles three perturbation types in one framework with ready-made baselines (mean, median, training sample, KNN, linear) shown beside it, so its own tables show how thin the margins are. **(my take)**
- **Main claim**: it predicts cell-state distributions for unseen chemicals, unseen genes (CRISPRa) and coding variants, and "significantly outperforms previous methods, particularly for predicting the effects of perturbing completely unseen genes". **(paper)**

## Research summary

- **Context**: the perturbation space is too large to measure, and most methods predict mean changes and are tied to one perturbation type. **(paper)**
- **Approach**: modular encoders, a cINN trained on paired perturbation-to-cell-state data; five random train/test splits per benchmark. **(paper)**
- **Results**: see Section 5.
- **Implications**: gains are real in the paper's tables but small beside simple baselines on several metrics; extrapolation stops at unseen cell types and unseen proteins. **(paper, my reading)**

## 2. Problem it solves

Predict the distribution of single-cell states after an unseen small molecule, CRISPRa/CRISPRi target, or missense variant, from the perturbation's own description (structure, GO annotation or protein sequence). **(paper)**

## 3. Method

- ChemicalVAE pretrained on 250,000 ZINC molecules; GenotypeVAE reconstructs GO annotation vectors (15,988 terms over 18,832 genes; a double perturbation takes the union of annotations; about 177 million possible single and double combinations); ESM (about 250M sequences) for protein sequences with small Gaussian noise added to avoid overfitting. **(paper)**
- cINN: invertible coupling blocks; "forward and inverse translations" use the same parameters. This invertibility is a modeling property of the translation; **the paper does not present an inverse intervention-design task** (the only uses of "inverse" are the coupling-block inverse and the cINN's reverse translation). **(paper)**

## 4. Data

LINCS-Drug (677,159 microarray profiles, 170 cell lines, 19,990 compounds; stereoisomers removed for the main benchmark, with five splits of 2,000 unseen perturbations each), sci-Plex (648,857 profiles, three cell lines, 180 compounds, with dose and cell-type covariates), Norman et al. CRISPRa in K562 (230 perturbations), and two coding-variant screens (Ursu: TP53 and KRAS in A549, 163 unique protein sequences retained; Jorge: hematopoiesis variants, 257 sequences). **(paper)**

## 5. Evaluation and results

Baselines: training-set mean and median, training samples, KNN in perturbation space, a linear model, chemCPA (LINCS), Biolord (sci-Plex, Norman), GEARS (Norman). Metrics: R² and Pearson on all genes and the top 50 DEGs, over five splits. All numbers are the authors' own. **(paper)**

| Benchmark | PerturbNet | Closest baselines (paper's tables) |
|---|---|---|
| LINCS-Drug, mean R² (Table 2) | 0.894 | Mean 0.881, KNN 0.873, chemCPA 0.862 |
| LINCS-Drug, median Pearson on DEGs | 0.971 | Mean 0.971 (tie), KNN 0.965 |
| sci-Plex, mean R² (Table 3) | 0.968 | Linear-adjusted 0.964, Linear 0.936, Biolord 0.554 |
| sci-Plex, mean R² on DEGs | 0.865 | Linear-adjusted 0.824, Biolord 0.658 |
| Norman, mean R² (Table 4) | 0.928 | Biolord 0.923, Training sample 0.912, KNN 0.901, GEARS 0.853 |
| Norman, mean R² on DEGs | 0.535 | Linear 0.489, GEARS 0.451, Biolord 0.436 |

The text adds: on Norman it is comparable to Biolord (two of five splits not significantly different) and similar to KNN or linear on one or two splits for DEGs; its advantage is clearest for completely unseen genetic perturbations ("0/1" and "0/2" targets seen) on large-effect genes. For coding variants, it beats all baselines except KNN on the Ursu data; most variants cause small shifts, so baselines look good on all genes. **(paper)** I did not read Table 5 or the Jorge results in detail.

## 6. Critical analysis

- **Limitations (paper)**: moderate performance relative to baselines in some cases; cannot predict unseen perturbations in unseen cell types; cannot extend to unseen proteins for coding variants; assumes every intervention succeeds and is nontoxic.
- **Weaknesses I see (my take)**:
  - On LINCS-Drug, the training-set mean is within 0.013 mean R² and ties on median DEG Pearson, which shows how much of the score is the shared response; the paper's own stereoisomer analysis shows leakage inflates scores until duplicates are removed.
  - Margins are over five random splits with no seed description in the text I read; "significantly" refers to per-split Wilcoxon tests.
  - The Norman comparison uses a linear baseline cited as strong, but PerturbNet's R² on DEGs (0.535) is only 0.046 above it.
  - Gene Ontology features are biased toward well-studied genes ([T7 in the insights file](../01-foundations/insights-and-open-questions.md)); "unseen genes" are unseen as perturbations, not as annotated genes.
  - The GATA1 analysis nominates variants and checks them against a crystal structure, which is a post hoc consistency check on a model prediction, not an experimental validation.
- **What would change my mind**: PerturbNet beating the training mean plus a ridge on a perturbation-referenced metric (Systema-style) for unseen genes in a context not in training.

## 7. Relevance to my research

- It is the reference for conditioning on chemical structure, GO annotations and sequence in one model; the "unseen perturbation, same cell type" regime is exactly what [E4.7](../04-experiments/README.md) and the Zo-1 retrieval result probe from the other side. **(my take)**
- Hypothesis worth testing **(my take, untested)**: **H-a**, PerturbNet's unseen-gene advantage on large-effect DEGs is explained by GO-neighbour retrieval (KNN in the GenotypeVAE space); a KNN on the same embedding matches it. Null: PerturbNet stays ahead. Needs the released model and Norman, which are small, so it is feasible; not run.

## 8. Related work

[norman-2019-genetic-interactions](norman-2019-genetic-interactions.md), [zo1-retrieval-not-pretraining](zo1-retrieval-not-pretraining.md), [state-arc](state-arc.md), [scldm-latent-diffusion](scldm-latent-diffusion.md), [gears](gears.md).

## Resources

- [Mol Syst Biol](https://doi.org/10.1038/s44320-025-00131-3) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12322087/) · [code](https://github.com/welch-lab/PerturbNet)
