# PerturBench: benchmarking ML models for cellular perturbation analysis

> Wu Y., Wershof E., Schmon S. M., Nassar M., Osiński B., Eksi R., Yan Z., Stark R., Zhang K., Graepel T. (Altos Labs; UCL). *PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis*. NeurIPS 2025 (Datasets & Benchmarks); arXiv 2408.10609 (v4, 2025-10-24). · Code: https://github.com/altoslabs/perturbench

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Full text read (arXiv PDF, main text and result tables 3 and 4; appendices only grepped; repo not opened).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a modular codebase (datasets, model framework, evaluation API), six datasets with OOD tasks, strong simple baselines, and a **rank metric** that checks whether a prediction is closer to its own perturbation than to others'. **(paper)**
- **Why it matters for the virtual cell**: a collapsed model that outputs one average response still has decent RMSE and cosine; only a retrieval-style metric exposes it. This is the template for the E0.4 harness.
- **Main claim**: no model or class clearly wins; simple baselines are competitive and scale better; fit metrics hide mode collapse. **(paper)**

## 2. Problem it solves

Benchmarks use different datasets and metrics. Perturbation models are used to *rank* perturbations for follow-up, yet existing metrics do not measure ordering. Mean-RMSE or cosine can look good under collapse. **(paper)**

## 3. Method

- **Tasks**: *covariate transfer* (train on perturbations in some cell lines/states, predict in others; e.g. Srivatsan20 holds out 30% of perturbations per line, but they are seen in the other two lines; Jiang24 holds out 70% of the perturbations in 9 of 30 states) and *combo prediction* (train on all singles plus 30% of doubles, test on the other 70%, Norman19). Extra scenarios: data scaling (nested subsets, same val/test) and imbalanced data. **(paper)**
- **Models**: CPA*, SAMS-VAE*, BioLord* (re-implemented core components; ablations CPA* noAdv, SAMS-VAE* (S)), GEARS, scGPT-embedding variants. **Baselines**: *Linear* (control-matched cell plus one linear layer of one-hot perturbation and covariates), *Latent Additive* (encode control and perturbation to latents, add, decode), *Decoder-Only* (no expression input; with covariates only, it simulates collapse as the lower bound). **(paper)**
- **Aggregation**: population means and log fold change; distributional metrics on full populations. **(paper)**
- **Metrics**: RMSE and cosine similarity of LogFC (fit); **rank metric** rank(x_i) = fraction of other perturbations j whose prediction is at least as close to the truth x_i as prediction i is, averaged over perturbations; 0 is perfect and 0.5 is random; each fit metric has a rank twin; calibration checked in Appendix C.7.5. **MMD** is the *energy distance* between predicted and true cells in gene space or PCA space (PCA fit on ground-truth test cells, 256 PCs); **DEG recall** from scanpy rank_genes_groups t-scores, top 20. **(paper)**
- **Rules**: HPO per model, dataset, task (optuna TPE, at least 60 trials, selection by RMSE + 0.1 x rankRMSE), then 4 more seeds at best hyperparameters. **(paper)**

## 4. Data

Srivatsan20 (chemical, 188 perturbations, 3 lines, 178k cells), Frangieh21 (248, 3 states, 218k), Jiang24 (219, 30 states, 1.63M cells), McFaline-Figueroa23 (525, 15 states, 893k), Norman19 (155 single + 131 dual, 91k), OP3 (144 small molecules, primary PBMCs, 296k). **(paper, Table 1)**

## 5. Evaluation and results

Rank metric: lower is better. All from the paper's tables (mean ± SD over seeds).

- **Norman19 combos (Table 3)**: Latent Additive cosine LogFC 0.79, rank 0.005; Linear 0.60 and 0.035; GEARS cosine 0.44, rank 0.051; CPA* 0.76, rank 0.0072. MMD-PCA: SAMS-VAE* (S) 0.74 vs LA 3.2 (lower is better), so the autoencoders model the distribution better while LA only learns the mean. DEG recall near zero for most. **(paper)**
- **Jiang24 (Table 4)**: Decoder-Only cosine 0.64 (best) with rank 0.32 (best); CPA* 0.60 and 0.40; SAMS-VAE* 0.59 and 0.45; LA 0.47 and 0.38; Linear 0.17 and 0.34. "None of the published models perform on par with our simple baselines, particularly on the rank metrics." **(paper)**
- **Srivatsan20**: Decoder (Cov), which has no perturbation information, scores well on cosine LogFC and RMSE but is no better than random on rank, i.e. one vector fits all perturbations in a cell line. Removing CPA's adversary or SAMS-VAE's sparse mask improves them. All models are poor on DEG recall. **(paper)**
- **Scaling**: most models improve with more data, but CPA* worsens on cosine and SAMS-VAE* worsens on rank; no model reaches rank below 0.4 on McFaline-Figueroa23 scaling. The scaling-law remark is only a hypothesis. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: re-implemented core components, not the exact public models; results depend on tuning; Decoder-Only models cannot model variance; DEG recall poor for all; noisy control matching and imperfect knockdown in CRISPR data are offered as explanations.
- **Weaknesses I see (my take)**:
  - Rank metric uses average expression, so heavy shared response (see [Systema](./systema.md)) can compress distances; the rank of a perturbed-mean prediction is near 0.5 by construction, which is useful, but rank in a panel dominated by one pathway is noisy. [principled evaluation](./principled-evaluation-perturbation.md) reports retrieval separates positive from negative references best, which supports the metric, while citing effect-scale dependence for L1/L2 retrieval.
  - Hyperparameters are selected by RMSE + 0.1 x rankRMSE; mixing the headline rank metric into model selection makes the comparison partly metric-driven (my reading; I did not check which split it is computed on).
  - No noise ceiling: a rank of 0.3 means nothing without the reproducibility ceiling of the data ([Reliable perturbations](./reliable-perturbations-ceiling-efficiency.md)).
  - Reported SDs are over training seeds at fixed splits; I found no between-split variance (not checked in the appendices).
- **What would change my mind**: full-distribution predictors (STATE, CellFlow) beating Latent Additive on rank and MMD together.

## 7. Relevance to my research

- Add rank (retrieval) plus energy distance in PCA space to the E0.4 harness; add a Decoder-Only-style control (no perturbation input) as the collapse floor.
- Falsifiable mini-experiments (public data):
  1. On Replogle K562 essential, train a co-expression-feature ridge model and a shuffled-label version. *Prediction: Pearson barely separates them (gap below 0.05) while rank separates them by more than 0.1; fails otherwise.*
  2. Compute the rank of the training-mean prediction on Norman and Replogle. *Prediction: about 0.5 on both; a lower value indicates leakage or a panel-wide effect strong enough to give the mean retrieval signal.*
  3. Compare rank under cosine vs L2 on Jiang-like subsets after scaling the perturbed-minus-control effect by 2x. *Prediction: L2 ranks move, cosine ranks do not.*

## 8. Related work

[VCBench](./vcbench-in-the-wild.md), [Systema](./systema.md), [CPA](./cpa.md), [principled evaluation](./principled-evaluation-perturbation.md), [Wong et al. controls](./crispr-informed-mean-simple-controls.md) (adopts the rank metric and these baselines), [PEREGGRN](./peregrn-expression-forecasting-benchmark.md).

## Resources

- https://arxiv.org/abs/2408.10609 · https://github.com/altoslabs/perturbench
