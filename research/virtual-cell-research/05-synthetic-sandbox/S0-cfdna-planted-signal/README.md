# D0: Can the protocol tell a planted tumor signal from an injected batch shortcut? (synthetic cfDNA)

> **SYNTHETIC / MOCK. For learning only.** Everything below is generated data with assumed constants. It validates a measuring instrument; it is not evidence about cancer biology. Formerly `D0` (moved here from `04-experiments/cfdna-diagnostics/`).


- **Roadmap phase**: diagnostic proposal, Track 1, experiment E0 ([proposal](../../00-plan/proposals/multimodal-diagnostic/proposal.md), [walkthrough](../../00-plan/proposals/multimodal-diagnostic/core-experiments.md)). Named `D0` here because `E0.x` IDs belong to the virtual-cell roadmap.
- **Status**: done (fully synthetic; no external data)
- **Started / finished**: 2026-12-26 / 2026-12-26

## Hypothesis

Four pre-registered hypotheses, each with a refutation condition. All thresholds were written in `scripts/run_d0.py` before the confirmatory run (seeds 0–19). Generator constants were calibrated on pilot seeds 1000–1004 only.

- **H1 (protocol)**: a model trained with label–batch confounding *c* ≥ 0.9 and a strong batch effect (*s* = 2) loses ≥ 0.20 sensitivity at 95% specificity when the test batch assignment is reversed (gap = unreversed − reversed), for at least one model class and both *c* = 0.9 and 0.99; the gap is ≤ 0.05 for every model class when *s* = 0 or *c* = 0.5; and it grows with *c*. **Null**: the gap does not track *s* and *c*.
- **H2 (detection limit)**: per-view sensitivity is monotone in tumor fraction (drop ≤ 0.05), the detection limit is stable across worlds (sd of log10 limit ≤ 0.30), the shuffled-label control stays ≤ 0.12, and halving the signal gain raises the limit by a factor of 1.5–3. **Null**: curves are non-monotone, unstable, or do not scale with the planted signal.
- **H3 (fusion)**: stacking beats the best single view (AUC) in an interior tumor-fraction band, with a 95% CI above 0, and the gain at ρ = 0 exceeds the gain at ρ = 0.8 by ≥ 0.05. **Null**: fusion never beats the best single view, or its gain does not depend on error correlation.
- **H4 (interpretability tools)**, at *s* = 2, N = 600 training samples: (a) ablating the planted tumor features (mean-ablation, vs. 100 random same-size groups) exceeds the null's 95th percentile in ≥ 80% of worlds when trained unconfounded; (b) batch is decodable from the hidden layer (probe AUC ≥ 0.9) but ablating the batch features stays within the null in ≥ 80% of those worlds ("decodable is not used"); (c) when trained with *c* = 0.99, batch-feature ablation exceeds the null in ≥ 80% of worlds, has a larger effect than the tumor group, and the top-|B| features overlap the batch features ≥ 0.40 (chance 0.14). **Null**: the tools cannot separate planted tumor features from batch features.

## Why it moves the research forward

This is the only experiment in the diagnostic proposal with a known answer, so it validates the *measuring instrument* before real cohorts are touched. If H1 holds, the reversed-batch protocol is worth running on real cohorts (and the realized-specificity check goes into the shared protocol). If H3 holds, E2 is worth its compute only near each view's detection limit and when view errors are not correlated. If H4 fails at the planned sample size, E3's claims need a larger N or must be demoted to group-level statements before any real result is interpreted. The detection-limit and CI tables set expectations for the month-6 feasibility gate. It does **not** show that a model learns real tumor biology: the tumor here is synthetic.

## Knowledge tested

- *Domain*: cfDNA views (fragment-length profile, region methylation, copy-number log-ratios), tumor fraction, batch/size-selection effects, why stage I–II signal sits near the detection limit.
- *Technical*: shortcut learning, reversed-confounding tests, thresholds fixed on training negatives, specificity drift, late vs early fusion, mean-ablation with random-group nulls, linear probes, power / CI width.

## Design

- **Data**: generated (see `src/cfdna_planted_mini/simulate.py`). Per sample: fragment-length histogram (40 bins, 100–220 bp), methylation at 300 regions (binomial reads), CNV log-ratios at 60 bins. Label 1 = tumor signal injected at tumor fraction *tf* (log-uniform 0.1–10%); label 0 = untouched. Tumor signal enters each view as a tilt along a planted direction (`w = gain·tf + nuisance`); batch enters as a shift on a disjoint planted feature set, scaled by *s*; a shared nuisance with correlation ρ across views mimics tumor-like confounders. All constants are assumptions (my take, general knowledge), not measurements.
- **Splits**: 600 training samples, balanced; cases fall in batch A with probability *c*, controls with 1 − *c*. Test sets (600 samples each): independent (0.5), unreversed (*c*), reversed (1 − *c*). A quarter of the training samples is held out to set the operating threshold on negatives only. 20 independent simulated worlds (seeds 0–19); patient = sample.
- **Models and baselines**: L2 logistic regression, gradient boosting (HGB), a compact MLP (32 hidden units), stacking (per-view logistic regressions + logistic meta-model); per view and fused. Controls: shuffled labels, batch-only oracle score, *tf* = 0 "cases" (unit test), *s* = 0 worlds.
- **Code / notebook**: this folder; see [CODE.md](./CODE.md).

## Metric and success criterion

Sensitivity at 95% specificity (threshold from held-out training negatives), **always reported with the realized specificity** in the test set, plus AUC. Detection limit = smallest *tf* at which sensitivity ≥ 50% (log-linear interpolation on the grid 0.1, 0.25, 0.5, 1, 2, 5, 10%). Uncertainty: bootstrap over the 20 worlds; patient-level bootstrap within a world for the sample-size table. Thresholds are listed in the hypotheses above.

## Results

Confirmatory run, seeds 0–19 (`results/summary.json`, `results/stage*.csv`, `results/run.log`). Pilot (5 seeds, `--quick`) in `results/summary_quick.json`. Sensitivities below are means over worlds.

**H2: detection limits** (single-view logistic regression; *s* = 1, no confounding) — **supported**.

| tumor fraction | 0.1% | 0.25% | 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|---|---|
| fragment view | 0.08 | 0.12 | 0.20 | 0.50 | 0.94 | 1.00 |
| methylation view | 0.07 | 0.09 | 0.16 | 0.28 | 0.69 | 1.00 |
| CNV view | 0.08 | 0.12 | 0.18 | 0.44 | 0.89 | 1.00 |
| fused (concatenated) | 0.08 | 0.14 | 0.27 | 0.63 | 0.99 | 1.00 |

Mean detection limits ≈ 1.0% (fragment), 1.5% (methylation), 1.1% (CNV), 0.8% (fused). Halving the gain moved every limit by ×2.0–2.1 (the expected ×2); the curves were monotone; the shuffled-label control peaked at 0.11 (chance 0.05; threshold 0.12 — close to the limit, so it is the margin to watch). The limits are set by my gain constants, so the *shape* (steep, ~one decade wide) transfers, not the numbers.

**H1: reversed-batch test** (*s* = 2, fused models) — **supported**.

| training *c* | model | independent | unreversed | reversed | gap |
|---|---|---|---|---|---|
| 0.5 | HGB / LR / MLP | 0.62 / 0.60 / 0.56 | 0.61 / 0.59 / 0.55 | 0.61 / 0.59 / 0.55 | 0.00 |
| 0.9 | HGB / LR / MLP | 0.64 / 0.63 / 0.59 | 0.85 / 0.84 / 0.81 | 0.43 / 0.41 / 0.36 | 0.42 / 0.43 / 0.45 |
| 0.99 | HGB / LR / MLP | 0.76 / 0.80 / 0.79 | 0.99 / 0.99 / 0.99 | 0.49 / 0.59 / 0.58 | 0.50 / 0.40 / 0.41 |

With *s* = 0 or *c* = 0.5 the gap stayed within ±0.023; the gap grew with *c* at *s* = 2. Three things the sensitivity column alone hides:

1. **Realized specificity collapses.** At *c* = 0.99, *s* = 2 the target 95% specificity becomes 94% (unreversed), 48% (independent) and **0.9% (reversed)** for all three model classes. Sensitivity at a fixed threshold can look acceptable (0.59 on the reversed test for LR) while the model flags nearly every control. The protocol must report realized specificity next to sensitivity.
2. **The independent test is already inflated** (sensitivity 0.80 vs 0.60 for the unconfounded model at the same *s*), because the threshold was calibrated on confounded negatives and the batch shift also raises scores of controls. Only the reversed or an unconfounded reference reveals this.
3. **A pure shortcut scores by construction**: the batch-only oracle has AUC 0.99 unreversed and 0.01 reversed at *c* = 0.99; the shuffled-label control stays at AUC 0.49–0.51 in all three tests.

**H3: fusion** (*s* = 0, no confounding) — **supported for stacking, not for the others**. Stacking's AUC gain over the best single view (max over the three views, an optimistic baseline) peaks at *tf* = 1% (+0.077, CI lower bound +0.071) and is ≈ 0 at ≥ 5% (all views saturated) and at 0.1% (all at chance). It shrinks with error correlation: +0.077 (ρ = 0), +0.062 (ρ = 0.4), +0.016 (ρ = 0.8). Concatenation helped less (+0.040 at best) and the compact MLP never beat the best single view (≤ 0.000). The pre-registered primary comparison was stacking; so "fusion helps" is conditional on *how* it is done at this N.

**H4: interpretability tools** — **not supported at the planned sample size** (a real result, not a bug: see the diagnostics below).

| criterion (s = 2) | N = 600 (primary) | N = 3000 (exploratory) |
|---|---|---|
| (a) tumor group above random-ablation null, unconfounded model | 35% of worlds (need ≥ 80%) | 80% |
| (b) batch decodable (probe AUC median) and ablation within null | 0.9997; 90% of worlds | 0.997; 60% of worlds |
| (c) batch group above null, *c* = 0.99 model | 100% | 100% |
| (c) median (batch effect − tumor effect), *c* = 0.99 | +0.38 | +0.39 |
| (c) top-|B| overlap with batch features, *c* = 0.99 (chance 0.14) | 0.46 | 0.44 |

The tools do flag a *used* shortcut (c) at every N, which is the dangerous direction. They fail at (a), the confirmation that the planted tumor features are used, at N = 600: the model spreads weight over highly redundant tumor features, mean-ablating one group changes the score less than the model's own noise, and the null is wide (MLP at N = 600 has AUC ≈ 0.83). At N = 3000 (a) reaches 80% but (b) drops to 60% — a better-trained model starts to use some batch signal even without confounding, so "decodable is not used" is itself sample-size dependent. The single-feature importance ranking (reported as diagnostic only, not pre-registered as a test) recovers the planted tumor features *worse* than chance (AUROC 0.33): redundancy dilutes per-feature ablation. Only group-level ablation against a random-group null worked.

**Sample-size table** (fused logistic regression, *s* = 1; mean of 20 worlds; CI = patient-level bootstrap half-width of sensitivity at 95% specificity):

| cases (and as many controls) | all tumor fractions: sens ± CI | tumor fraction < 1%: sens ± CI | specificity CI half-width |
|---|---|---|---|
| 20 | 0.57 ± 0.20 | 0.20 ± 0.16 | 0.08 |
| 50 | 0.57 ± 0.13 | 0.22 ± 0.11 | 0.06 |
| 100 | 0.60 ± 0.09 | 0.20 ± 0.08 | 0.04 |
| 200 | 0.59 ± 0.07 | 0.23 ± 0.06 | 0.03 |
| 500 | 0.59 ± 0.04 | 0.23 ± 0.04 | 0.02 |

**Deviations from the design** (all made before the confirmatory run, on pilot seeds):
- Stage 5 originally scored single-feature attribution (AUROC for recovering planted tumor features) as the pre-registered test. The pilot showed the metric is ill-posed under redundancy (and the fragment view is compositional: a tilt moves every bin, so it has no crisp tumor-feature set). The test became group-level ablation vs. a random-group null; ground-truth tumor features are defined on the methylation and CNV views only; the single-feature AUROC is kept as a diagnostic.
- The "decodable but not used" case was not constructed by hand; it arises naturally in the unconfounded model with a strong batch effect.
- H4 was run at N = 600 (primary) and N = 3000 (exploratory) after the pilot showed (a) depends on N. The N = 3000 numbers are not part of the verdict.
- The confirmatory CI is a bootstrap over 20 independent worlds, not over patients within one world (patient-level bootstrap is used only in the sample-size table).

## Conclusion

- **Verdict**: H1 supported, H2 supported, H3 supported (stacking only), H4 **not supported** at N = 600 (the tool detects a used shortcut but cannot confirm that planted tumor features are used).
- **What I learned**:
  - The reversed-batch test does separate a shortcut from signal, but the number to watch is the **realized specificity** (0.9% on the reversed test) rather than sensitivity: a model can lose half its sensitivity or keep most of it, depending on the threshold, and still be useless.
  - An unreversed or "independent" test is not a safe reference once the training set is confounded; calibrating the threshold on confounded negatives inflates the independent-test result as well.
  - Detection limits live in a narrow band (about one decade of tumor fraction between "chance" and "saturated"); fusion only pays inside that band, only when views make independent errors, and only with a simple late-fusion design here. Low-tumor-fraction (stage I–II-like) sensitivity needs ≈ 200 cases for a ±0.06 CI and ≈ 500 for ±0.04.
  - Interpretability claims need group-level nulls; single-feature attribution is misleading under redundancy, and at N = 600 the check "the model uses the tumor features" is not reliable. This is a sample-size warning for proposal E3, not a pass.
  - Limits: the tumor is synthetic, the generator is simpler than real cfDNA, the model classes are small, and all constants (gains, noise, batch size) are assumptions. These results say the protocol and tools behave as designed *when the signal is as planted*; they say nothing about whether real stage I–II signal exists.
- **Progress signal met?**: yes: the protocol's failure modes are now measured instead of assumed, and one of the proposal's tools (E3 ablation) has a documented minimum sample size.
- **Next step**: (1) add realized specificity and a "reversed or unconfounded reference" requirement to the proposal's shared protocol; (2) restrict E3 claims to group-level ablation with random-group nulls, and require a power check at the real N; (3) repeat with real healthy cfDNA as the background (semi-synthetic injection into FinaleDB) before E1; (4) log in the research log once its pending repair is approved.
