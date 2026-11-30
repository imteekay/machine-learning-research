# Simple controls exceed best deep learning algorithms (CRISPR-informed mean)

> Wong D. R., Hill A. S., Moccia R. (Pfizer). *Simple controls exceed best deep learning algorithms and reveal foundation model effectiveness for predicting genetic perturbations*. Bioinformatics 41(6):btaf317 (June 2025). PMC12202205 · Code: https://github.com/pfizer-opensource/perturb_seq (Zenodo 10.5281/zenodo.15352937)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Full text read (Europe PMC XML: methods, results, start of discussion; supplement and repo not read).

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: shows that a *CRISPR-informed mean* (training perturbed-cell mean, with the target gene set to 0 for CRISPRi or doubled for CRISPRa) beats GEARS and fine-tuned scGPT, and runs weight-ablation controls showing scGPT's pretrained weights and transformer add nothing on this task. **(paper)**
- **Why it matters for the virtual cell**: it provides a reusable *control-experiment recipe* (random init, withhold encoder, withhold transformer, drop transformer) for testing whether pretraining helps a task, and a baseline that encodes the trivially predictable biology.
- **Main claim**: no statistically significant benefit from foundation weights or attention (PD difference 0.004, P = 0.89, no-pretraining vs full fine-tune). **(paper)**

## 2. Problem it solves

GEARS and scGPT are the state of the art on three popular Perturb-seq datasets, yet are rarely compared against a mean that exploits what is known about the experiment. And for foundation models there was no standard test of whether pretraining helps the downstream task. **(paper)**

## 3. Method

- **Splits**: each unique perturbation (including each Norman combination) assigned to exactly one of train/val/test; splits published. **(paper)**
- **Baselines**: mean model (mean of training perturbed cells), CRISPR-informed mean, and Wu et al.'s Linear Additive / Latent Additive / Decoder Only. **(paper)**
- **Metrics**: PearsonΔ (PD) and PearsonΔ on top-20 DE genes (PDED), following GEARS/scGPT, plus the PerturBench rank metric (0 perfect, 0.5 random). Stats: two-sided t-test; for model comparisons n = 30 per model (3 datasets x 10 independently trained models, fixed test set). **(paper)**
- **Ablations (scGPT)**: random init; foundation input encoder removed; transformer blocks removed (randomized); LoRA fine-tuning; "Simple Affine" (scGPT without transformer encoder); MLP in place of the transformer. **(paper)**

## 4. Data

GEARS-hosted Adamson (CRISPRi), Norman (CRISPRa), Replogle K562 essential (CRISPRi), all K562. The authors found that the GEARS Adamson labels mark perturbed cells as controls (discrepancy against GSE90546 metadata), took the largest of the three experiments (UPR) as "Corrected Adamson UPR" and released it (Zenodo 14337872). **(paper)** Correcting the labels did not change results much. **(paper)**

## 5. Evaluation and results

- **Mean vs DL**: mean beats GEARS on PD across the three datasets (difference of means 0.07, P = 0.01) and scGPT (0.10, P = 1.6e-4), but on PDED not significantly (scGPT beats mean on 2 of 3 datasets, difference 0.04, P = 0.14). **(paper)**
- **CRISPR-informed mean** beats GEARS (PD +0.08, P = 9.3e-4) and scGPT (+0.11, P = 8.1e-6); PDED vs GEARS +0.10 (P = 0.002) and vs scGPT +0.03 (P = 0.03). On Norman (CRISPRa) it lags GEARS slightly (PDED 0.03) and is level with scGPT. Rank metric: 4.7 to 213.9 times better than GEARS and 3.9 to 155.4 times better than scGPT depending on dataset. Four-fold cross-validation agrees. Some perturbations remain where DL wins. **(paper)**
- **Why the mean works**: a perturbed cell group's average profile correlates strongly with the average of all other perturbed cells (Fig. 1c); the target gene is the main place where the two differ, measured by Wasserstein distance. **(paper)**
- **Foundation ablations**: no-pretraining vs full: PD 0.004 (P = 0.89), PDED 0.01 (P = 0.75). Without input encoder: PD 0.01, PDED 0.006. Without transformer weights: PD 0.006, PDED 0.02. LoRA slightly underperforms full fine-tuning. Simple Affine matches scGPT-without-pretraining (PD 0.02, P = 0.49; PDED 0.02, P = 0.24) while scGPT trains 19 to 20 times slower and is about 1.6 times larger. **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: the CRISPR-informed mean cannot be used in zero-shot settings (dataset means differ), cannot capture gene-gene interactions or nuanced changes, and needs a known target (not for small molecules).
- **Weaknesses I see (my take)**:
  - Evidence is three K562 datasets and scGPT only; "foundation models are not effective" is a claim about scGPT on this task. t-tests treat 10 seeds x 3 datasets as n = 30, but only 3 independent datasets and one fixed test split, so the P values overstate certainty (seeds are not independent samples of datasets).
  - The comparison happens on PD, which [Systema](./systema.md) shows is dominated by systematic variation; the CRISPR-informed mean gains mostly through the target gene, a trivial component. That suggests scoring excluding the target gene ([PEREGGRN](./peregrn-expression-forecasting-benchmark.md) does).
  - PDED differences are not significant, so the headline holds mainly for PD and rank.
  - Rank evaluation here compares to the all-gene mean of cells; ties for constant predictions yield a random rank by construction, so the 4.7 to 213.9x improvement is a ratio of small rank numbers and has little meaning as a multiplier.
- **What would change my mind**: pretrained weights helping when the test perturbations are scored excluding the target gene and when fine-tuning data are reduced to a small fraction.

## 7. Relevance to my research

- Adopt the weight-ablation recipe for any foundation model we evaluate in Phase 4 (random init vs pretrained with the same hyperparameters, 10 seeds), and add the CRISPR-informed mean as a baseline.
- Falsifiable mini-experiments (public data):
  1. On Replogle K562 essential, compute PD of mean vs CRISPR-informed mean with the target gene included vs excluded. *Prediction: the CRISPR-informed gain over the mean shrinks by at least half when the target is excluded; fails otherwise.*
  2. Fine-tune a small pretrained gene-embedding model vs the same architecture from random init on 5%, 20% and 100% of training perturbations. *Prediction: a pretraining advantage appears only at 5%; if there is none at any size, pretraining is inert here.*
  3. Re-test the mean vs DL gap under dataset-level resampling (bootstrap over perturbations, not over seeds). *Prediction: CIs for PD differences are wider than the seed-based ones and cross zero on Norman.*

## 8. Related work

[PerturBench](./perturbench.md), [Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [PEREGGRN](./peregrn-expression-forecasting-benchmark.md), [Systema](./systema.md), [scGPT](./scgpt.md), [GEARS](./gears.md), [calibrated metrics](./calibrated-metrics-dl-outperform.md).

## Resources

- https://pmc.ncbi.nlm.nih.gov/articles/PMC12202205/ · https://github.com/pfizer-opensource/perturb_seq
