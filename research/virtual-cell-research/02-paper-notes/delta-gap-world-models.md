# Delta Gap: global Pearson hides how hard perturbation prediction is

> Junhui Gao (Shanghai Jiao Tong University). *The Delta Gap: Cellular World Models for Perturbation Response Prediction Are Far Harder Than Global Correlation Implies*. arXiv preprint (2026). arXiv: 2611.10658 · Code: github.com/gaojunhui68/Delta-Gap (placeholder README only; full release promised on publication)

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference, not the authors' claim.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: read (full text via arXiv HTML; last ~5k chars of supplementary tables not read; repo not inspected)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: (paper) Argues global Pearson over all genes is inflated because most genes do not change; proposes scoring the delta (prediction or observation minus control) and shows GEARS looks excellent globally but poor on deltas.
- **Why it matters for the virtual cell**: (my take) Another independent argument that headline metrics overstate perturbation-model skill; delta-space metrics should be the default in my evaluation harness.
- **Main claim**: (paper) On Replogle K562 essential, GEARS has global Pearson 0.977 but delta Pearson 0.076, below the trivial LinearPerturb baseline (mean training delta, 0.267).

## 2. Problem it solves

(paper) Standard global correlation is dominated by unchanged genes, so it hides the failure to predict perturbation-specific change. The paper quantifies this "delta gap" and tries to localize where the remaining gap comes from.

## 3. Method

- (paper) Delta metrics: Pearson of predicted vs observed delta, top-20 DE gene Pearson, direction accuracy.
- (paper) Post-hoc fixes without retraining: random walk with restart on a control co-expression graph (alpha 0.7, T 10); kNN matching that averages true deltas of training perturbations with most similar predicted deltas.
- (paper) Delta-aligned training: per-condition delta-correlation loss added to MSE (lambda 1.0 or 3.0); variant with amplitude calibration on top-20 genes (eta 0.3).
- (paper) Negative result: a cosine triplet loss for representation geometry did not improve delta Pearson.
- (paper) Oracle kNN gives an upper bound used to attribute the residual gap to perturbation representation geometry rather than decoder capacity.

## 4. Data

- (paper) Replogle K562 essential: 509 held-out unseen perturbations, 5,000 genes. Norman (described as A549 overexpression screen in the paper; I would double-check, Norman 2019 is usually K562 CRISPRa): 107 held-out conditions.
- (paper) 30 cells per condition (RTX 4060 8GB limit), seeds 1-3. Both datasets public.
- Both already standard; no new entry needed in [datasets](../03-data/datasets.md).

## 5. Evaluation and results

(paper) Replogle delta Pearson: GEARS 0.076; RWR on GEARS 0.103; kNN on GEARS (k=50) 0.211; LinearPerturb 0.267; delta-aligned (lambda 3) 0.179; DA+kNN 0.217; DA+amplitude calibration 0.184 +/- 0.007 (3 seeds); oracle kNN 0.592. LinearPerturb beats GEARS about 3.5x; DA reaches 2.35x GEARS and beats LinearPerturb on direction accuracy (0.680 vs 0.567) and gene recovery (1.52 vs 1.19). Norman: gap smaller (about 1.6x); DA+kNN 0.694 vs GEARS 0.565. Zero-shot Replogle to Norman (741 shared genes, 8 conditions): DA 0.328, GEARS 0.158, LinearPerturb 0.070.

Baselines: the mean-delta linear baseline is strong and is the key comparator. (my take) Note DA does not beat it on Replogle delta Pearson.

## 6. Critical analysis

- Limitations (paper): only GEARS as deep model; two datasets; 30-cell downsampling; newer models (PRiMeFlow, scDFM, OCOO-T) untested; internal inconsistencies acknowledged (GEARS Norman 0.548 in Table 2 vs 0.565 in Table 5; 0.192 vs 0.184 for amplitude calibration).
- Weaknesses I see (my take): single-author, tiny-compute setup; 3 seeds; code not yet released so unreproducible; the dataset description of Norman needs checking; the oracle-bound attribution to "geometry" is an inference from one bound.
- What would change my mind: the LinearPerturb gap persisting (or not) with full cells and stronger models such as scGPT-based or STATE-type predictors.

## 7. Relevance to my research

- (my take) Supports the hypothesis that benchmark-reported gains are metric artifacts; relevant to any claim that foundation models improve perturbation prediction.
- Hypotheses worth testing:
  1. On Norman 2019 (K562 CRISPRa) with GEARS-style splits, delta Pearson of the mean-training-delta baseline will exceed that of a pretrained-embedding ridge model; falsified if ridge exceeds it by a margin outside seed variance.
  2. On Replogle K562 essential, kNN-on-delta post-hoc correction improves delta Pearson of any trained model; falsified if it does not for a non-GEARS model (e.g. ridge on gene embeddings).
  3. Global Pearson and delta Pearson rank models differently; compute rank correlation across 4-5 models on both datasets; falsified if rankings agree.

## 8. Related work

(paper) GEARS, CellOracle, GraphVCI, flow-matching models (PRiMeFlow, scDFM, OCOO-T), scGPT, and metric critiques (AUPRC-based evaluation, Diversity-by-design, VCBench). See also [calibrated-metrics-dl-outperform](calibrated-metrics-dl-outperform.md).

## Resources

- https://arxiv.org/abs/2611.10658
- https://github.com/gaojunhui68/Delta-Gap

## Tested in E4.6

[E4.6](../04-experiments/perturbation-and-causality/E4.6-delta-gap-norman/README.md) ran the delta-gap check on Norman 2019 doubles: global Pearson 0.986 to 0.998 for every method including no change; additive reaches top-20 delta Pearson 0.975 (mean 0.79). Note: Norman is K562 (scPerturb metadata), not A549 as this paper's text says.
