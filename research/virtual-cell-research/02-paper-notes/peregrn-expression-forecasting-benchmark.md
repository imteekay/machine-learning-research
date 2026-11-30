# PEREGGRN: a comparison of computational methods for expression forecasting

> Kernfeld E., Yang Y., Weinstock J. S., Battle A., Cahan P. (Johns Hopkins). *A comparison of computational methods for expression forecasting*. Genome Biology 26:388 (2025-11-17); bioRxiv 2023.07.28.551039. DOI: 10.1186/s13059-025-03840-y · Code: GGRN / PEREGGRN (see paper's availability section; repo not opened)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Full text read via Europe PMC (PMC12621394): intro, results through the baseline and network experiments, and discussion; Methods and the three additional files not read.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read (main text)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a modular regression "grammar" (GGRN) plus a benchmark (PEREGGRN) of 11 uniformly formatted perturbation datasets with a strict held-out-perturbation split and 8 metrics. **(paper)**
- **Why it matters for the virtual cell**: the earliest large benchmark to put the training-mean baseline first. It also documents that conclusions depend on the metric, the split and the baseline, and that the directly targeted gene must be handled specially.
- **Main claim**: for novel genetic perturbations the mean or median of the training data is almost always the top performer; most evaluations are negative. **(paper)**

## 2. Problem it solves

Expression-forecasting tools were mostly tested by their authors on a few datasets, with tuning that allows researcher degrees of freedom, and no neutral comparison across cell types or against mean baselines. **(paper)**

## 3. Method

- **GGRN**: nine scikit-learn regressors (including mean and median dummy predictors), optional prior GRNs as feature masks (10 published networks; dense and empty as controls), steady-state vs matched-control prediction, multi-iteration prediction, cell-type-specific or global models, container interface to external tools (CellOracle-style, GEARS, Geneformer). Samples where gene j is the direct target are excluded when fitting gene j. **(paper)**
- **Split design**: no perturbation condition appears in both train and test; controls and a random subset of conditions go to training, a disjoint set goes to test. Starting from the average control, the perturbed gene is set to 0 (knockout), or to its observed post-perturbation value (knockdown, overexpression), and predictions are scored on all genes *except* the targeted one, to avoid "illusory success" from predicting that a knocked-down gene goes down. **(paper)**
- **Metrics (Table 3)**: proportion of genes with correct direction, Spearman, MAE, MSE, MSE on top-100 genes, Pearson on top-100, overlap of top-100 sets, and cell-label accuracy via a Louvain-cluster classifier (for reprogramming). **(paper)**
- A bias-variance discussion of MSE vs MSE on subset vs on low-dim embeddings is in Additional File 2 (not read). **(paper)**

## 4. Data

Eleven datasets (plus subsets): Nakatake (PSC reprogramming, also a resampled single-cell simulation), Joung (TF overexpression, H1), Norman (CRISPRa, K562), replogle1 (CRISPRa), replogle2/3 (CRISPRi K562: all expressed / essential genes), replogle4 (CRISPRi RPE1), Adamson, Freimer (CD4 T cells), Dixit, Frangieh (with IFN-gamma v1, v2, v3). Quality control: removed samples where the target did not move as expected (73% of overexpressed transcripts increased in Joung, about 92% in Nakatake and replogle1); replicate Spearman of logFC checked, and replogle2/3/4 mostly lack guide-level replicates. **(paper)** Datasets overlap the repo's existing list except Joung, Nakatake and Freimer (new to it, my check was by name only).

## 5. Evaluation and results

- **Regression vs baseline**: "the mean or median baseline was almost always the top performer" over nine regressors and a linear-embedding baseline; some gains over the baseline on Nakatake and replogle3 for cell-label accuracy only. **(paper)**
- **Networks**: ridge on TF features from ten prior networks, with dense and empty controls, did not improve on the baselines (I read only the setup before the cutoff; details of the outcome are in Fig. 3, not read). **(paper)**
- **Cross-study synthesis**: studies with the mean baseline find it best; those without it show GEARS winning; the authors expect the mean would beat GEARS if included. Top-gene metrics (top 100 DE) frequently gave slight positive results for non-baseline models, but no method consistently predicted *which* genes change most, so the top DE genes must be known in advance (circular). MSE, MAE and Spearman favored baselines; noise in control samples lets baselines get high correlations between observed and predicted fold change. **(paper)**
- **Recommendations**: always include the training mean (and median for MAE); omit or specially handle directly targeted genes; use pre-specified, exactly repeatable experiments with strong baselines across many biological contexts. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: focus on interpretable GRN-based methods; replicates are lacking for the largest screens (replogle2/3/4). I did not read a formal limitations section. Most data are cancer or stem-cell lines (my take).
- **Weaknesses I see (my take)**:
  - Predictions start from the *average control* and the target gene is set by hand; this hands the model the strongest single signal. Scoring excludes the target gene, but neighboring pathway genes still partly inherit it.
  - Mean baselines are strong partly because of panel-wide shared response ([Systema](./systema.md)); the paper identifies the effect but does not remove it. Training-mean is not an "uninformative" baseline but a systematic-variation predictor.
  - No noise ceiling or DRF-type calibration; poor replicate correlations in the large datasets mean the ceiling may be low, so "baseline wins" could be ceiling-limited ([Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md)).
  - Genome Biology licence is CC BY-NC-ND; reuse of figures is restricted (notes only).
- **What would change my mind**: a baseline-beating method that also wins on controls matched for cell-cycle and panel composition.

## 7. Relevance to my research

- E0.4 harness rules adopted from here: train/test disjoint by perturbation condition, mean baseline first, exclude the target gene, report several metrics because their order differs.
- Falsifiable mini-experiments (public data):
  1. On Adamson and Norman (GEARS-processed), score the training mean with and without excluding the target gene. *Prediction: including the target gene inflates top-20 Pearson by more than 0.05 for the CRISPR-informed mean and almost not for the plain mean; fails if both change by less than 0.01.*
  2. For one dataset score mean, ridge-on-embedding and a shuffled-label control under the paper's eight metrics. *Prediction: the order of the three changes across metrics (MSE vs top-100 Pearson); fails if all eight agree.*
  3. Hold out all perturbations of one pathway (grouped split) versus random hold-out on Replogle essential. *Prediction: ridge-on-embedding loses its edge over the mean under the grouped split.*

## 8. Related work

[Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [PerturBench](./perturbench.md), [Wong et al.](./crispr-informed-mean-simple-controls.md), [Systema](./systema.md), [CellOracle](./celloracle.md), [GEARS](./gears.md).

## Resources

- https://doi.org/10.1186/s13059-025-03840-y · https://pmc.ncbi.nlm.nih.gov/articles/PMC12621394/
