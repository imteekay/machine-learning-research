# Deep-learning genetic perturbation models do outperform uninformative baselines on well-calibrated metrics

> Miller, Mejia, Leblanc, Wang, Swain, de Lima Camillo (Shift Bioscience; Toronto/Vector collaborators). *Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines on Well-Calibrated Metrics*. bioRxiv 2025.10.20.683304 (2025-10-21, v1, not peer reviewed). Authors declare Shift Bioscience employment. · Code: https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines

Conventions: **(paper)** = stated in the paper; **(code)** = read from the repo; **(my take)** = my own inference. Read via an HTML full-text fetch (about the first 100k of 110k characters: main text, methods, results; the last 9.6k characters, Table 1 values and supplement not read). No numbers below beyond those stated in the text; Table 1 means are not quoted.

- **Roadmap phase(s)**: [Phase 4](../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction); Evaluation Science track
- **Status**: read (main text; tables and supplement not read; repo not opened)
- **Read on**: 2026-11-30

## 1. TL;DR

- **What**: a rebuttal to "DL does not beat simple baselines" built on *metric calibration*: a metric is only informative if it separates a positive control from a negative control.
- **Why it matters for the virtual cell**: before comparing models, check that the metric can tell a technical-replicate-grade prediction from the mean. A metric with no dynamic range makes every comparison noise.
- **Main claim**: MSE and control-referenced Pearson (PearsonΔctrl) are poorly calibrated on most datasets; with calibrated metrics (WMSE, weighted R², normalized inverse rank) DL models beat mean, control and linear baselines. **(paper)**

## 2. Problem it solves

- Ahlmann-Eltze et al., Kernfeld et al. and others found the training mean or a linear model matching deep models. This paper says the metric is at fault: in Replogle22 K562 genome-wide, the *technical duplicate* (predict half of a perturbation's cells from the other half) is worse than the mean baseline under MSE for about 95% of perturbations. If a replicate loses to the mean, MSE cannot be measuring perturbation signal. **(paper)**

## 3. Method

- **Negative control**: mean baseline (average of per-perturbation means, equal weight). Also a control baseline (average of 8,192 unperturbed cells). **(paper)**
- **Positive control**: technical duplicate, and an *interpolated duplicate* that blends duplicate and mean per gene with weight alpha = 1 - p_DEG (adjusted DE p-value from the held-out half): strongly DE genes follow the duplicate, weak ones shrink to the mean. **(paper)**
- **Dynamic range fraction (DRF)**: empirical gap between positive and negative control divided by the ideal gap (negative control to perfect, MSE = 0 or Pearson = 1). Near zero means the metric cannot tell them apart. **(paper)**
- **13 metrics**: MSE, weighted MSE (WMSE); ten delta metrics (similarity Pearson or R-squared x reference control mean or perturbed mean x gene set all/DEG/continuous weights), including PearsonΔctrl; and Normalized Inverse Rank (NIR) for global structure. **(paper)**
- **Baselines**: control, mean, linear (PCA + ridge, following Ahlmann-Eltze), additive for combos. **Models (8)**: scGPT, GEARS, PRESAGE, scLambda, and MLP probes on frozen gene embeddings (Geneformer, ESM2, scGPT, GenePT). **(paper)**

## 4. Data

About 2.5M cells, 14 Perturb-seq datasets from 9 studies, via scPerturb, Zenodo, Figshare, GEO. Named: Norman19 (100 singles, 124 doubles), Replogle22 K562 genome-wide (randomly subsampled to 2,500 perturbations for memory) and K562 essential (about 2,045 genes), Nadig25 HepG2, Wessels23 (28 genes, 157 pairs). No new data released. **(paper)**

## 5. Evaluation and results

- **Calibration**: MSE and PearsonΔctrl are poorly calibrated in most datasets (PearsonΔctrl slightly better; calibration improves with perturbation strength). Weighted metrics, NIR and WMSE are consistently calibrated. **(paper)**
- **Unseen single genes (K562)**: under MSE/PearsonΔctrl models do not generally beat mean and linear; under WMSE, the weighted metric and NIR most do; on every metric at least one deep model beats linear, mean and control. Nadig25 HepG2 mirrors this. **(paper)**
- **Combos**: Norman19 additive baseline captures about 88% of the ideal gap on the best-calibrated metrics; PRESAGE beats it on 5 of 13 metrics; only 31 of 4,950 pairs (0.63%) are in training. Wessels23: PRESAGE beats additive on 12 of 13 metrics with 39 of 378 pairs (10.3%) in training. The authors advise against Norman19 alone as a combo benchmark (additive saturated). **(paper)**

## 6. Critical analysis

- **Limitations (paper)**: only a subset of prior metrics tested; a calibrated metric is not necessarily biologically meaningful; subset of datasets, combo coverage in training may matter; unseen-context generalization (new cell types, donors) not evaluated.
- **Weaknesses I see (my take)**:
  - Calibration is defined against positive controls built from the same data; the interpolated duplicate uses held-out DE p-values, so the positive control is partly tuned to reward DE-weighted metrics. WMSE and weighted R-squared come from the same group's earlier work, so there is circularity risk; independent replication is missing.
  - Weighting by DE evidence is exactly the family that [Systema](./systema.md) warns can reward the shared, strongly-DE genes of a panel. A weighted metric can be well calibrated against replicates and still be won by the perturbed mean. The two papers are complementary, not opposed: calibrate (DRF) and then de-bias (reference choice).
  - "Uninformative baseline" means mean/control; the stronger baselines (additive, kNN on embeddings, CRISPR-informed mean from [Wong et al.](./crispr-informed-mean-simple-controls.md)) are less central, and the one stronger baseline (additive) is rarely beaten.
  - The technical-duplicate ceiling inherits clonal pseudoreplication ([Shared clones](./shared-clones-random-halves.md)), so DRF may be overstated in pooled screens.
- **What would change my mind**: an independent group reproducing the ranking under DRF-calibrated metrics, and showing the DL advantage survives perturbed-centroid re-referencing and a clone-aware ceiling.

## 7. Relevance to my research

- Add to the E0.4 harness: a split-half technical-duplicate positive control (ceiling), a control-mean and training-mean negative control, and report DRF per metric before reporting any model.
- Falsifiable mini-experiments (public data):
  1. On Replogle K562 essential, compute for MSE, PearsonΔctrl, WMSE the fraction of perturbations where the split-half duplicate beats the mean. *Prediction: near 5% for MSE (paper reports ~95% failure on the genome-wide set); fails if on K562 essential the duplicate beats the mean under MSE for more than 50%.*
  2. Rank a ridge-on-GenePT baseline vs the mean under MSE, PearsonΔctrl and a DEG-weighted R-squared. *Prediction: order flips between MSE and the weighted metric on at least one dataset.*
  3. Compute DRF of each metric after perturbed-centroid re-referencing (Systema). *Prediction: DRF drops for PearsonΔ; if it does not, the two critiques are not about the same failure.*

## 8. Related work

[Deep learning vs linear](./deep-learning-vs-linear-baselines.md), [Systema](./systema.md), [principled evaluation](./principled-evaluation-perturbation.md) (uses the same DRF idea across seven datasets), [mode collapse](./diversity-by-design-mode-collapse.md), [PEREGGRN](./peregrn-expression-forecasting-benchmark.md).

## Resources

- https://www.biorxiv.org/content/10.1101/2025.10.20.683304v1 · https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines
