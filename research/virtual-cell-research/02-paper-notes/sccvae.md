# SCCVAE: a mechanistic causal model inside a VAE for unseen genetic perturbations

> Liu E, Zhang J, Uhler C. *Learning genetic perturbation effects with variational causal inference*. PLOS Computational Biology (2026; e1013194; first published 2026-02-02; open access, CC BY). DOI [10.1371/journal.pcbi.1013194](https://doi.org/10.1371/journal.pcbi.1013194) · PMID 41628222 · [PMC12885384](https://pmc.ncbi.nlm.nih.gov/articles/PMC12885384/) · bioRxiv preprint 10.1101/2025.06.05.657988. Code: not located in the text I read; **not inspected, not run.**
>
> The research table lists "SCCVAE" and credits the Tejada-Lapuerta review ([causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md)), whose text does not mention it. This is the primary paper.

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo (none); **(my take)** = my inference.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read, main text (Introduction, Methods, Results, Discussion) from the PMC XML. **Not read**: S1 Text (identifiability Note A, hyperparameters Note B, extra results Notes C), and the tables and figures themselves, so **no numeric results are quoted here**.
- **Read on**: 2026-12-10

## 1. TL;DR

- **What**: a VAE whose latent space carries a linear structural causal model. Control cells are encoded to exogenous variables Z (n = 512 modules); a perturbation is a "shift" S_p on those modules that propagates through a learned DAG A, giving U_p = (I − A)⁻¹(Z + c_p·S_p); a decoder maps U_p to expression. **(paper)**
- **Main claim**: better extrapolation to unseen single-gene perturbations than GEARS, scGPT and a control baseline, and on par with the linear baseline of Ahlmann-Eltze et al. on bulk metrics. **(paper)**
- **Why it matters**: it is a clean test of "does a causal inductive bias help extrapolation?", with ablations against a conditional VAE, a pre-specified graph and a random graph. **(my take)**

## 2. Method

- Perturbation label for an unseen gene: top principal components of that gene's expression across control cells (genes that co-express get similar labels). **(paper)**
- Training loss: reconstruction MSE plus β·KL on control cells plus γ·MMD on perturbed distributions. **(paper)**
- **Penetrance c_q for unseen perturbations is chosen by grid search to minimise MSE of the predicted pseudo-bulk against the observed bulk expression of that same perturbation.** **(paper)**

## 3. Data and splits

- Replogle et al. essential-gene CRISPRi screens: K562 (m = 8,563 genes) and RPE1 (m = 8,749). Main analysis: K562 perturbations with at least 200 cells and a logistic-regression classifier score above 0.6 against controls, giving N = 279 perturbations. **(paper)** See [replogle](replogle-2022-genome-scale-perturb-seq.md).
- In-distribution: 70/10/20 cell split per perturbation. OOD: 20% of perturbations held out, five splits so every perturbation is tested once; hyperparameters chosen on a validation set per split. **(paper)**

## 4. Evaluation

Six metrics (MSE, Pearson of expression change, MMD, energy distance, fraction of genes changing in the wrong direction or not changing), on all essential genes and on the top 50 highly variable genes; mean and standard deviation across test perturbations. **(paper)** The tables hold the numbers; I did not read them.

## 5. Reported results (qualitative, as written in the text)

- Beats GEARS and control on every metric except Pearson correlation, where all three are similar but SCCVAE has lower variance. **(paper)**
- scGPT has better Pearson and direction metrics, but worse MMD and energy distance than control. **(paper)**
- Linear baseline: "similar metrics" on bulk; SCCVAE adds distribution-level output the linear model cannot give. **(paper)**
- Ablation: learned graph beats conditional VAE, GSP-inferred graph and random graph on MMD and MSE; the random graph wins the direction metrics, which the authors attribute to over-tuned shifts. **(paper)**
- Interpretability: latent distance correlates with MMD from control; mediator, ribosomal, proteasome and replication genes cluster in U_p, including held-out ones (UMAP, qualitative). **(paper)**

## 6. Critical analysis

- **Test-time information in the OOD protocol (my take).** Penetrance c_q is fitted to each held-out perturbation's own observed pseudo-bulk. The authors say this is needed because guide efficiency varies, but it means the "unseen perturbation" prediction is conditioned on a bulk measurement of that perturbation. Compare against a baseline given the same information (for example the linear model with a fitted scale) before reading the margin as extrapolation from regulatory structure.
- **Thin gap to the linear model.** The paper itself reports parity on bulk metrics and notes the linear model may do well because held-out perturbations have guide efficiencies similar to training ones. **(paper)** The distributional advantage is real only against baselines that do not model distributions.
- **Perturbation label is co-expression.** The input to the shift encoder is a PCA of control expression, so a part of the "causal" benefit may be co-expression similarity. The random-graph ablation controls for the graph, not for the label. **(my take)**
- **Causal claims are not tested against interventional ground truth.** The learned A is not compared with known regulation in the main text; "identifiable perturbation modules" are clusters in a UMAP. Identifiability is argued in S1 Text Note A (not read). **(my take)**
- **Subset selection.** 279 perturbations chosen because a classifier separates them from controls, which removes the hardest, weak-effect cases. **(paper)** Results on the unfiltered set are in S1 Text.
- **Seeds**: five splits are averaged, but I found no repeated training seeds in the main text. **(paper)**
- **What would change my mind**: a linear-plus-scale baseline given the same pseudo-bulk shift selection, run on the full unfiltered K562 set.

## 7. Relevance to my research

- It is the "causal prior vs flexible model" comparison inside one architecture, which complements [E4.9](../04-experiments/perturbation-and-causality/E4.9-causal-graph-edit-validation/README.md) (graph edits) and the linear-baseline results in [deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md). **(my take)**
- Hypothesis (untested): **H-a**, a linear model with the same per-perturbation fitted scale closes the SCCVAE margin on MMD-free metrics. This needs the data and the model; not run.
- **No POC warranted** here: it needs the Replogle data (large) and the authors' code, and the abstract synthetic test planned as E4.10 targets a different question.

## 8. Related work

[replogle](replogle-2022-genome-scale-perturb-seq.md), [deep-learning-vs-linear-baselines](deep-learning-vs-linear-baselines.md), [causal-ml-single-cell-genomics](causal-ml-single-cell-genomics.md), [lcd-clipr-latent-causal-diffusions](lcd-clipr-latent-causal-diffusions.md).

## Resources

- [PLOS Comput Biol](https://doi.org/10.1371/journal.pcbi.1013194) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12885384/)
