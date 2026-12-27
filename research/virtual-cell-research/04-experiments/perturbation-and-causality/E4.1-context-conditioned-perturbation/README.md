# E4.1 / E4.2: Does ATAC context reduce OOD error, and where?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4 (Master's H1)
- **Status**: done (H rejected for E4.1; E4.2 exploratory)
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis (pre-registered, written before any model was run)

- **H (E4.1)**: the same predictor conditioned on RNA + ATAC context has lower error than the RNA-only version for (a) an *unseen TF knockout* and (b) an *unseen cell context*, and beats the best baseline (global mean, context mean, perturbation-only ridge) on at least 2 of 3 metrics after Systema-style centering.
- **Null**: no difference beyond the bootstrap CI, or the gain disappears after centering.
- **H (E4.2)**: the ATAC gain concentrates in some perturbation classes (TF families) and cell types rather than being uniform. *Null*: the gain is uniform (no ATAC × class interaction).

## Why it moves the research forward

This is the Master's thesis question. A gain supports context-aware virtual cells and justifies richer context later (space). A clean negative result says the thesis must change what "context" means and is itself reportable, given the field's evaluation record (E0.4, E4.4: mean baselines are hard to beat).

## Knowledge tested

- *Domain*: why accessibility would gate a knockout's effect; erythroid differentiation as the setting where TFs act in a stage-specific way (GATA1, KLF1, TAL1, GFI1B).
- *Technical*: same-model ± feature ablation, OOD split design (leave-one-TF-out, leave-one-context-out), Systema centering, E-distance relative to no change, split-half noise ceiling, paired Wilcoxon over folds, mixed model for the interaction.

## Design

- **Data**: Perturb-Multiome GSE274113 (CRISPRi in CD34+ erythroid differentiation, 44,805 cells, 19 TFs + non-targeting; prepared in [E3.3](../../multiomics-chromatin/E3.3-chromatin-predicts-response/) and read from its `data/` folder). Contexts are cell type × day with at least 30 non-targeting cells; a TF-context pair is observed with at least 15 knockout cells.
- **Target**: Δ = mean(KO) − mean(NT) in the context, over the 500 highest-variance genes in NT cells (panel chosen without using knockout effects).
- **Perturbation embedding**: correlation of the TF's mRNA with the panel across NT cells (observational prior, 8 PCs). It is the same in all models.
- **Context embedding**: PCA of NT pseudobulk RNA (6 PCs) or NT pseudobulk ATAC (6 PCs, peaks open in more than 2% of NT cells). Only NT cells are used, which is what exists at prediction time.
- **Models** (the learned ones share one architecture: ridge on [p, c, p⊗c], alpha picked by inner leave-one-TF-out CV on training pairs): global mean of training Δ; context mean; ridge with the perturbation only; + RNA context; + ATAC context; + RNA and ATAC context.
- **Splits**: unseen TF (leave one TF out, every context of it held out); unseen context (leave one context out, every TF held out).
- **Scale-down**: no GEARS or pretrained backbone is used; 19 TFs is a small perturbation set, and ATAC is measured, not imputed (E3.2 is not used). Seeds only affect cell subsampling for E-distance and the noise ceiling.

## Metric and success criterion (decided before running)

- Pearson of Δ over the 50 true top-DE genes; Pearson after subtracting the training mean Δ of the same context (Systema-style); MAE over all 500 genes; E-distance in 30-PC space relative to no change.
- Paired Wilcoxon across held-out folds, bootstrap 95% CI of the mean difference.
- H (E4.1) holds if RNA + ATAC beats RNA-only and the best baseline on at least 2 of the 3 metrics (Pearson-centered, MAE, E-distance), with CI excluding 0 in at least one split.

## Results

19 TFs, 16 contexts (cell type × day), 295 observed TF-context pairs, 500-gene panel. Three seeds (they only change the cell subsampling for E-distance, so Pearson and MAE are identical across seeds). Means below; `results/e41_seed*.json`, `results/per_pair_seed*.parquet`, `results/e42.json`.

| Split | Model | Pearson top-50 | Pearson centered | MAE | E-dist (÷ median no-change) |
|---|---|---|---|---|---|
| unseen TF | global mean | 0.251 | 0.081 | 0.075 | 4.39 |
| | context mean | 0.708 | 0.000 | 0.065 | 2.35 |
| | ridge, perturbation only | 0.705 | 0.113 | 0.065 | 2.27 |
| | ridge + RNA context | 0.697 | **0.119** | **0.064** | 1.72 |
| | ridge + ATAC context | 0.699 | 0.084 | 0.065 | 2.23 |
| | ridge + RNA + ATAC | 0.695 | 0.105 | 0.065 | 1.73 |
| unseen context | global mean | 0.091 | 0.000 | 0.076 | 4.80 |
| | context mean (falls back to global) | 0.088 | -0.042 | 0.076 | 4.87 |
| | ridge, perturbation only | 0.144 | **0.105** | 0.076 | 4.43 |
| | ridge + RNA context | **0.155** | 0.103 | 0.077 | 4.92 |
| | ridge + ATAC context | 0.126 | 0.066 | 0.077 | 5.08 |
| | ridge + RNA + ATAC | 0.145 | 0.085 | 0.078 | 5.12 |

Paired tests, RNA + ATAC minus RNA-only (per held-out TF, n = 19; per held-out context, n = 16):
- unseen TF: centered Pearson -0.014 (CI -0.027 to -0.001, p = 0.09), MAE +0.0006 (worse, CI 0.0003 to 0.0009, p = 0.002), E-distance -0.06 (CI -0.34 to 0.21, p = 0.86).
- unseen context: centered Pearson -0.018 (CI -0.030 to -0.006, p = 0.03), MAE +0.0008 (worse, p = 0.002), E-distance +0.31 (CI 0.02 to 0.64, p = 0.13, worse).
- RNA + ATAC beats the best baseline on centered Pearson only against the context mean (+0.11 and +0.12, which is the residual part, not the context), and not against it on MAE or E-distance.

**Noise ceiling.** Split-half Pearson of the observed top-50 Δ is 0.54, which is 0.70 after Spearman-Brown correction to full size. The context mean already reaches 0.71 for an unseen TF: that metric is saturated by the shared response in a context.

**E4.2 (exploratory, one seed because Pearson and MAE do not change with the seed).** Gain = (centered Pearson of RNA + ATAC) − (RNA only).
- By TF class (classes fixed before looking at gains): erythroid core TFs (GATA1, KLF1, TAL1, GFI1B, LDB1, LMO2, NFE2) -0.018 unseen TF / -0.036 unseen context; progenitor regulators (GATA2, RUNX1, MYB, BCL11A, PRDM16, SOX12) -0.033 / -0.028; myeloid, stress and signalling TFs (SPI1, IRF1, IRF9, FOSL1, ATF4, SNAI2) **+0.011 / +0.015**.
- The class effect is statistically detectable (mixed model with a random TF intercept, likelihood-ratio p = 0.008 unseen TF and 0.012 unseen context; Kruskal p < 0.001), but it is the *opposite* of the prediction: ATAC helps a little only for non-lineage TFs and hurts for the lineage-defining ones.
- By cell type, gains are negative everywhere except polychromatic erythroblasts (+0.003); BFU-E and basophilic erythroblasts lose most (-0.05, -0.04).
- Not done: the "genes with many distal peaks" stratum (the prep has no gene coordinates).

Deviations and limits: the model is a ridge on pseudobulk Δ, not a deep model, and GEARS was not run. Contexts are only 16, so the ATAC embedding is 6 numbers fitted on at most 15 contexts and is largely redundant with the RNA embedding at this granularity. ATAC is measured, not imputed. The E-distance column is noisy: a mean shift added to every NT cell is often worse than no change, because many CRISPRi-treated cells carry no effect.

## Conclusion

- **Verdict**: E4.1 H rejected: RNA + ATAC does not beat RNA-only for either split on any of the three metrics (it is slightly worse on MAE and centered Pearson). E4.2: not supported as stated (the gain is not on chromatin regulators), and the small class dependence is exploratory.
- **What I learned**: (1) in this data, a context-level response (the mean Δ of the same context) is already at the noise ceiling on the usual top-50 Pearson, so only centered or residual metrics can show skill. (2) The part of the response that is specific to a TF is weakly predictable (centered Pearson 0.10 to 0.12 against a split-half ceiling that is far higher) from a co-expression prior. (3) Adding 6 ATAC dimensions on 16 contexts adds variance, not signal. (4) ATAC context has no edge over RNA context for an unseen cell state, which agrees with E3.3: in differentiating erythroid cells RNA state already encodes the chromatin state.
- **Progress signal met?** Yes for the thesis: a skeptical reviewer would accept this table, and it says the thesis needs a context that is not collinear with RNA (more contexts, other tissues or cell lines, or chromatin at single-cell resolution) before H1 can be tested fairly.
- **Next step**: repeat with more contexts (Replogle K562 / RPE1 plus another line, imputed ATAC from E3.2) and add a GenePT-style text prior to the perturbation embedding (extension 1 in the foundations notes).

## Learnings ledger

- *Biology*: knockout response in erythroid differentiation is mostly a stage-level shared program; the TF-specific remainder is small and not predicted by TF-mRNA co-expression plus context. *Confirms E0.5, E4.4*.
- *Biology*: chromatin accessibility of untreated cells, summarised per cell type and day, is not independent of RNA state during differentiation, so it adds no predictive information for an unseen stage. *Confirms E3.3*.
- *Biology (exploratory)*: the only class where ATAC context helped slightly was non-lineage TFs (SPI1, IRF1, IRF9, FOSL1, ATF4, SNAI2), whose effect may depend on cell-state-specific accessibility; lineage TFs (GATA1, KLF1, TAL1) act through programs that RNA state already captures. *New, hypothesis only*.
- *ML*: top-50 Pearson on Δ is saturated by the context mean (0.71 vs a corrected ceiling of 0.70); report centered Pearson and MAE. *Confirms E4.4*.
- *ML*: a same-architecture ablation needs a fallback for unseen contexts (the context mean falls back to the global mean) and a context-level base term, otherwise a learned model loses for the wrong reason (first run: 0.44 vs 0.71). *New*.
- *ML*: per-pair relative E-distance is unstable when the no-change distance is tiny (values of 15 and negative); normalise by the median no-change distance. *New*.
- *ML*: split-half correlation underestimates the noise ceiling at full size; apply Spearman-Brown. *New*.
