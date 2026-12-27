# E4.8: Does retrieval transport across four Replogle-Nadig lines beat the mean, and does prediction size tell you when to trust it?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4
- **Status**: done (H1, H2, H3 supported; transport task only)
- **Started / finished**: 2026-12-06 / 2026-12-06

Paper: [Zo-1](../../../02-paper-notes/zo1-retrieval-not-pretraining.md) (re-implementation of its transport idea; the released weights are gated, so none are used).

## Hypothesis

- **H1 (transport beats the generic response)**: for a knockdown measured in the other three lines, the uniform average of its z-normalised responses in those lines predicts the held-out line's response better than the perturbed-mean baseline after removing the mean (centered Pearson Δ), in all four held-out lines.
- **H2 (a closed-form operator adds over plain transport)**: fitting the Zo-1 operator (per-gene diagonal ridge + rank-128 correction) on the held-out line's own fit perturbations improves centered Pearson Δ over the plain donor average by ≥ 0.03 in at least 3 of 4 lines.
- **H3 (norm as a reliability score)**: the norm of the centered prediction ranks held-out perturbations by realised centered Pearson Δ (pooled Spearman ≥ 0.4), and answering only the top half by that score raises mean centered Pearson Δ by ≥ 0.05 over answering all.
- **Null**: donor average ≈ shuffled-donor control (H1); operator ≤ donor average + 0.03 (H2); Spearman < 0.4 or top-half gain < 0.05 (H3).

## Why it moves the research forward

Zo-1 claims that transport of measured effects plus a 0.5M-parameter operator beats pretrained models, and that the size of the prediction signals trust. If H1-H2 hold on four lines with a metric that cannot be won by a constant vector, the context baseline for [E4.1/E4.2](../E4.1-context-conditioned-perturbation/) and any ATAC-context model is "donor transport + closed-form operator", and a model must beat it, not a single-line ridge ([I16, I17, I22](../../../01-foundations/insights-and-open-questions.md)). If they fail, the paper's headline gains come from the metric (raw Pearson Δ, DE tables) or the comparison model, not from transport, and I do not add retrieval to the thesis baselines. If H3 holds, selective prediction is a free feature for the screening work (E6.5, E6.7).

## Knowledge tested

- *Domain*: shared essential-gene knockdown programs vs line-specific responses; four CRISPRi lines (K562, RPE1, HepG2, Jurkat); what a z-normalised pseudobulk delta is.
- *Technical*: transport vs pooled mean, centered (perturbation-referenced) metrics, reduced-rank ridge, falsification controls (shuffled donors), selective prediction (accuracy-coverage), paired bootstrap over perturbations.

## Design

- **Data (new vs earlier runs: HepG2 and Jurkat were never used; 4 lines instead of 2)**:
  - HepG2 and Jurkat CRISPRi essential screens (Nadig 2025, GEO GSE264667, raw single cell: 145,473 and about 260k cells). Streamed over HTTP by `scripts/build_pseudobulk.py` (nothing stored; disk is tight). Per cell CP10k → log1p, z-scored per gem group against that gem group's non-targeting controls (Replogle's convention), mean per perturbation, ≥ 25 cells.
  - K562 (essential/GWPS) and RPE1 z-normalised pseudobulk from [E4.4](../E4.4-target-or-shortcut/CODE.md) (figshare, already on disk). **Deviation to report**: those two come from Replogle's own pipeline and use no activity filter here beyond ≥ 25 cells, while HepG2/Jurkat use my re-implementation of the same normalisation, so cross-line scale may differ slightly. The per-gene diagonal rescale in the operator absorbs scale; the plain donor average does not, and that is a stated limitation.
  - Genes: intersection across the four lines, then the 2,000 with the largest mean variance of the perturbation response across lines (response variance only, no perturbation labels; mirrors the paper's G = 2,000).
  - Perturbations: genes knocked down in all four lines (the transport task, per Zo-1 Table 1).
- **Splits**: leave-one-line-out. For target line L, donors are the other three. Operator fit uses 5-fold CV over perturbations within L (fit on 4/5, test on 1/5), 3 repeats. The donor average and perturbed mean use no L-line response of the test perturbation.
- **Models**:
  1. perturbed mean (mean of fit perturbations in L), the constant baseline;
  2. donor average (uniform over the three other lines);
  3. donor average, shuffled across perturbations (negative control);
  4. operator, diagonal ridge only (µ = 0.1);
  5. operator, diagonal + rank-128 (λ = 10), Zo-1 genetic-transport settings;
  6. operator on shuffled donors (negative control).
- **Metrics (per test perturbation, target gene's own column excluded)**: centered Pearson Δ (prediction and truth minus the perturbed mean of fit perturbations), the same on the 50 genes with the largest centered effect, raw Pearson Δ reported only for contrast.
- **Reliability**: score = ‖centered prediction‖; baselines for the ordering: donor agreement (mean pairwise correlation of the three donor profiles) and random.
- **Code**: `src/zo1_mini/core.py`, `scripts/build_pseudobulk.py`, `scripts/run_e48.py` (`--quick` pilot), tests in `tests/`.

## Metric and success criterion (set before running)

- H1 holds if, in each of 4 lines, donor average − perturbed mean centered Pearson Δ has a bootstrap 95% CI (10,000 resamples over perturbations) above 0 **and** donor average − shuffled donors ≥ 0.05.
- H2 holds if (operator 5 − donor average) ≥ 0.03 median centered Pearson Δ in ≥ 3 of 4 lines, and operator 6 (shuffled) does not show the same gain (gap ≥ 0.03 smaller).
- H3 holds if pooled Spearman(norm, realised centered Pearson Δ) ≥ 0.4 and top-half minus all ≥ 0.05; it must also beat random ordering by that margin. Reported separately per line and for both operator-based and donor-average predictions.
- A secondary stratification by effect size (above vs below the median centered effect norm in L) is reported, because the paper itself says every method's apparent accuracy moves with effect size. Not used for the verdict.
- Seeds 0-2. No thresholds change after the pilot.

## Results

1,743 knockdowns measured in all four lines, 2,000 genes (from 6,551 shared), leave-one-line-out, 5-fold × 3 repeats over perturbations; medians over perturbations of the repeat-averaged scores (`results/confirmatory/summary.json`, `per_run.csv`, figure `results/confirmatory/e48.png`). The pilot (`results/pilot/`) used the same thresholds. HepG2 (145,473 cells) and Jurkat (262,956 cells) pseudobulk were built by streaming from GEO (about 7 and 11 min, nothing stored).

Median centered Pearson Δ on the held-out line (perturbed mean = 0 by construction):

| Held-out line | shuffled donors | donor average | operator, diagonal | operator, rank 128 | operator, shuffled donors |
|---|---|---|---|---|---|
| K562 | 0.003 | 0.371 | 0.424 | **0.503** | 0.006 |
| RPE1 | 0.100 | 0.471 | 0.475 | **0.693** | -0.004 |
| HepG2 | 0.051 | 0.427 | 0.420 | **0.518** | 0.003 |
| Jurkat | 0.018 | 0.375 | 0.401 | **0.506** | 0.001 |

- **H1 holds in 4/4.** Donor average − perturbed mean: +0.36 to +0.42 mean centered Pearson Δ (all bootstrap 95% CIs far above 0, e.g. K562 [0.351, 0.371]); donor average − shuffled donors ≥ 0.37 median.
- **H2 holds in 4/4.** Rank-128 operator − donor average: +0.120 (K562), +0.131 (RPE1), +0.061 (HepG2), +0.109 (Jurkat), all ≥ 0.03; the same operator on shuffled donors falls to ≈ 0, so it is not capacity. Most of the gain comes from the rank term, not the diagonal (diagonal alone: -0.007 to +0.053 over the donor average, ≥ 0.03 in K562 only). Top-50-gene centered Pearson: donor average 0.65-0.76, operator 0.75-0.84.
- **H3 holds.** Spearman(operator prediction norm, realised centered Pearson Δ) = 0.57 / 0.57 / 0.58 / 0.62 per line (pooled 0.62); top half by norm minus all: +0.115 / +0.098 / +0.100 / +0.112 (random ordering ≈ 0.000). The norm beats the alternatives: the norm of the plain donor average ranks at 0.14-0.30 (gain 0.03-0.06), donor agreement at -0.30 to 0.38 (gain -0.06 to +0.07).
- **Raw Pearson Δ tells a different story (contrast, not in the verdict).** Perturbed-mean raw Pearson is 0.29-0.58, higher than the plain donor average on RPE1 (0.577 vs 0.417) and close elsewhere (0.29 vs 0.40 K562, 0.30 vs 0.39 HepG2, 0.32 vs 0.35 Jurkat); only the operator clearly beats it (0.44-0.70).
- **Effect-size strata (not in the verdict).** Above-median centered effect size: donor 0.29-0.46, operator 0.62-0.75; below median: donor 0.30-0.66, operator 0.41-0.60. The operator gains most on strong perturbations in every line; on RPE1 the plain donor average is *better* on weak ones (0.663 vs 0.294).
- **Exploratory, post hoc (`results/confirmatory/exploratory_norm_vs_strength.json`)**: the prediction norm tracks true effect size (Spearman 0.70-0.74), so part of H3 is "strong perturbations are easier". After controlling for effect size the partial Spearman is 0.37 / 0.40 / 0.37 / 0.48, and within the weakest effect-size tertile the norm-accuracy Spearman is -0.12 / 0.27 / 0.08 / 0.22 (≈ 0), rising to 0.62-0.79 in the strongest tertile.

Deviations and limits:
- Only the **transport** task (query perturbation measured in the other three lines). Unseen-perturbation (STRING kernel) and zero-shot (Eq. 11 control rescaling) were not tested.
- K562/RPE1 pseudobulk come from Replogle's pipeline; HepG2/Jurkat from my re-implementation of its z-normalisation (CP10k, log1p, per-gem-group z against controls, sd floor 0.05). Cross-line scale could differ; a single scalar rescale of the donor average (exploratory) does not help: it hurts K562 (0.187 vs 0.371) and Jurkat (0.286 vs 0.375) and is neutral on RPE1 and HepG2, so a global scale mismatch is not what limits plain transport, but per-gene scale differences are not excluded.
- Linear operator in z-space, not log1p-delta space as in Zo-1; no flow, no decoder, no count-level or DE metrics; no comparison with State, GEARS or any foundation model, so this says nothing about "beats pretraining".
- The operator is refitted per target line from ~1,400 of that line's own perturbations (the paper's few-shot regime), so it is not zero-shot.
- Gene selection uses response variance over all perturbations (unsupervised, no labels); the 1,743 shared perturbations are essential-gene heavy, so shared programs dominate.
- No activity filter; weak perturbations are noise-dominated.

## Learnings ledger

- Biology: essential-gene knockdown responses transfer between four unrelated CRISPRi lines at centered Pearson 0.37-0.47 by simple averaging, well above shuffled donors (≈ 0-0.10); RPE1 shuffled donors reach 0.10, i.e. a shared strength axis is partly predictable from any donor. (*new*; consistent with E4.4's cross-line reference 0.183 on K562 vs RPE1 alone)
- Biology: line-specific structure is learnable by a low-rank map from the donor average: +0.06 to +0.13 centered Pearson over plain transport, and the gain is largest on strong perturbations. (*new*)
- ML: the gain comes from the rank-128 cross-gene term, not the per-gene rescale (diagonal alone ≈ donor average), and both vanish on shuffled donors. (*new*)
- ML: prediction norm is a cheap reliability score (Spearman ~0.6, +0.10 mean accuracy on the top half) that beats donor agreement, but it is substantially an effect-size proxy and is uninformative among the weakest perturbations. (*new*; supports Zo-1's norm finding, *qualifies* it)
- Evaluation: raw Pearson Δ would have hidden all of this: a constant mean already scores 0.29-0.58 raw and beats the plain donor average on RPE1. (*confirms E4.4, I2*)
- Method: streaming raw h5ad over HTTP into per-group sums gives pseudobulk of 400k cells with no disk use (~18 min). (*new*)

## Conclusion

- **Verdict**: H supported (H1, H2 and H3 all meet their pre-registered thresholds in the transport task).
- **What I learned**: see the ledger. Transport + a closed-form low-rank operator is a strong, cheap context baseline on four lines, in line with Zo-1's mechanism. The paper's *unseen-perturbation* and *pretraining* claims are not tested here. The reliability signal is real but largely tracks effect size.
- **Progress signal met?** Yes: a four-line leave-one-line-out harness with shuffled-donor controls, centered metrics and selective-prediction curves that any context-aware model (E4.1/E4.2 follow-ups, an ATAC-conditioned one) must beat, on the largest perturbation data used so far in the repo (~400k cells streamed, 2 new lines).
- **Next step**: (1) add the STRING-kernel unseen-perturbation arm and compare with E4.4's response-embedding prior under the same centered metric; (2) test Eq. 11 control-rescaling for zero-shot lines in log1p-delta space (needs controls for all four lines); (3) re-run the reliability check with an effect-size-matched ordering; (4) if weights access is granted, score released Zo-1 on the same split.
