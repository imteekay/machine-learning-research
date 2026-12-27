# E3.3: Does baseline chromatin predict which cells respond to a TF knockout?

- **Roadmap phase**: [Phase 3](../../../00-plan/roadmap.md#phase-3-multi-omics-and-epigenetic-context) · Hypothesis ladder rung: 3
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: in Perturb-Multiome data (GSE274113, primary human erythroid differentiation), the baseline accessibility of a TF's *dependent* sites (measured in matched control cells, before any perturbation) predicts how strongly a knockout cell's target program changes, beyond cell context, baseline expression of the target program, depth and knockdown efficiency. *Null*: it adds no more than random, frequency-matched peak sets.

## Why it moves the research forward

This is the smallest direct test of the Master's hypothesis (chromatin gates the response) before building the full model. If it holds, E4.1 (RNA + ATAC conditioning) has a mechanism to exploit and a figure for the thesis motivation. If it fails, the thesis should target other context (chromatin remodelers, cell state from RNA) or a different readout.

## Knowledge tested

- *Domain*: erythroid TFs (GATA1, KLF1, TAL1, GFI1B...), pioneer vs settler activity, TF-dependent vs constitutive accessible sites, differentiation stage as a confounder (cells at later stages have different open chromatin and different TF activity).
- *Technical*: heterogeneous treatment effects, matched-control baselines, sample splitting to avoid selection leakage, partial R² (Frisch-Waugh), a matched random-peak null.

## Design

- **Data**: GSE274113, four replicates: rep4 (day 7), rep8 (day 9), rep10 (day 11), rep16 (day 14): 44,805 cells, 19 TF targets + 3,763 non-targeting (NT) cells. RNA: 4,008 genes (top 4,000 by detection + the 19 targets). ATAC: peak calls differ per replicate, so peaks are merged into 195,588 consensus regions and the 40,000 most detected are kept (binary).
- **Deviation from the roadmap**: no motif scan (no genome FASTA / JASPAR here). A TF's regulatory sites are defined *functionally*: the 500 peaks that lose accessibility most in knockout vs NT cells in a discovery half. Reported as "TF-dependent peaks", not motif accessibility.
- **Per TF**: split KO and NT cells 50/50 within each replicate. Discovery half: top-100 DE genes (program score `s`, signed by the t-statistic) and the 500 TF-dependent peaks. Evaluation half: each KO cell is matched to its 30 nearest NT cells (same replicate, RNA PCA-50 excluding program genes and the TF). Response = `s` of the KO cell − mean `s` of its NT neighbours. Baseline accessibility = mean over the neighbours of the fraction of cell-accessible peaks that are TF-dependent (depth-normalised). Context covariates: modal cell type of the neighbours, replicate, neighbours' mean `s` (baseline program level), KO cell log depth, the TF's own RNA level.
- **Model**: response ~ covariates (R²₀) vs + baseline accessibility (R²₁). Partial R² = R²₁ − R²₀.
- **Null**: 200 random peak sets of the same size matched on detection frequency. Empirical p per TF, BH over TFs.
- **Responsive TF**: Cohen d (KO vs NT program score, evaluation half) ≥ 0.3 and ≥ 100 evaluation KO cells.
- **Code**: package `chromresp_mini`.

## Metric and success criterion (set before running)

Over responsive TFs: H holds if ≥ 50% have BH q < 0.05 against the matched-peak null with a positive coefficient (more open at baseline → stronger response) and the median partial R² ≥ 0.01. A significant negative coefficient counts against the simple "gating" reading. Secondary: the same statistic using the KO cell's own ATAC (post-perturbation, so not a baseline), and the added value over baseline RNA of the program.

## Results

Three independent discovery/evaluation splits (seeds 0–2), 19 TFs each (`results/per_tf_seed*.csv`, `summary_seed*.json`). A first run found a data bug (int16 overflow of raw RNA counts produced negative counts); it was fixed (int32), the data rebuilt and all seeds rerun, and these are the reported numbers.

- **Responsive TFs** (Cohen d ≥ 0.3 on the program score in the evaluation half): 4 of 19 in every seed (GATA1, GFI1B, RUNX1 always; TAL1 or MYB). Median d over seeds: GATA1 0.46, GFI1B 0.39, RUNX1 0.35, TAL1 0.30; most TFs are below 0.2, so a per-cell response is only measurable for a few TFs.
- **Pre-registered criterion**: BH q < 0.05 with a positive coefficient in **0 of 4** responsive TFs in all three seeds (required ≥ 50%); median partial R² of the TF-dependent peaks 0.008 / 0.016 / 0.013 (seed 0 / 1 / 2) against a median matched-random-peak null of 0.008 / 0.008 / 0.003. **H not supported.**
- **Exploratory, all 19 TFs** (uncorrected p < 0.05 against the matched null): 2, 5 and 6 TFs per seed, mostly positive (1/2, 3/5, 5/6), but the set changes between seeds (FOSL1 and MYB recur, SPI1 in 2 of 3). Median partial R² over TFs 0.008 against null 0.004 (Wilcoxon over TFs p = 0.12). Spearman between the response strength (d) and partial R² is 0.56.
- **Own-cell ATAC** (the knockout cell's own, post-perturbation, accessibility of the same sites): median partial R² 0.006 across all TFs but 0.10 to 0.16 for GATA1, GFI1B and NFE2. That is a readout of the perturbation (sites that close in the cell go with a stronger RNA response), not a baseline predictor.
- **Baseline program expression in the matched controls** adds more than baseline chromatin (median partial R² 0.018, up to 0.13 for LDB1, RUNX1, SOX12), partly regression to the mean.
- **Synthetic check** (`tests/`): a planted gating effect gives partial R² 0.79 vs null 0.0002, and no effect gives p > 0.05.

Deviations and limits: no motif scan (TF sites defined functionally from the discovery half); matched controls are chosen by RNA state, which already captures most chromatin variation in erythroid differentiation, leaving little independent chromatin signal; Cas9 knockout efficiency is only proxied by the TF's own RNA; 4 of 14 replicates (days 7, 9, 11, 14, one each) and 40,000 of 195,588 consensus regions.

## Conclusion

- **Verdict**: H not supported at this resolution (inconclusive-to-negative): no responsive TF shows baseline chromatin adding to the response beyond a matched random peak set, though the direction is mostly positive.
- **What I learned**: (1) per-cell knockout response is only measurable for the few TFs with large effects (GATA1, GFI1B, RUNX1, TAL1). (2) For those, chromatin of the *same* cell after the perturbation tracks the response strongly (R² 0.10 to 0.16), but chromatin of matched controls before the perturbation does not. So ATAC in a virtual cell works as a readout of the effect, and imputing "baseline" ATAC from RNA state (E3.2) is unlikely to help beyond the RNA state itself. (3) Always use a matched random-peak null and re-split: uncorrected per-TF p-values were unstable across seeds. (4) Check count dtypes; int16 overflow silently made negative counts.
- **Progress signal met?** Partly: this is a thesis-motivation figure in the negative direction. The Master's H1 should be evaluated on E4.1's OOD error, not assumed from baseline chromatin, and the thesis should consider post-perturbation chromatin as an auxiliary target (multi-task) rather than only a conditioning input.
- **Next step**: motif-based accessibility (chromVAR) on a larger share of the 14 replicates; a paired design with matched ATAC measured on the same cell before perturbation is impossible, so test with timepoint ordering (earlier-day ATAC predicting later-day response). E4.1/E4.2 remain open.
