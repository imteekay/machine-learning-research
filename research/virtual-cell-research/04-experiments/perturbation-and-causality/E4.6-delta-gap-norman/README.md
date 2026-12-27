# E4.6: Does the delta gap hold on Norman double perturbations?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Driving paper notes**: [Delta Gap](../../../02-paper-notes/delta-gap-world-models.md), [AmbiModBench](../../../02-paper-notes/ambimodbench.md), [unified framework benchmark](../../../02-paper-notes/unified-framework-benchmark-scfms.md)

## Hypothesis

- **H1 (metric)**: global expression Pearson cannot tell a no-change control from a good predictor on Norman 2019 double perturbations (range across all methods < 0.02), while delta Pearson spreads them by > 0.5.
- **H2 (model)**: a learned combiner (per-gene calibrated additive, kernel ridge on single-perturbation deltas) beats the plain additive baseline on top-20-DE delta Pearson by ≥ 0.03 on held-out doubles. *Null*: additive is not beaten.

## Why it moves the research forward

The Delta Gap and AmbiModBench say learned virtual cells barely beat mean/additive references on Replogle. Norman is the standard combinatorial benchmark, so it is where "does a model learn interactions" is asked. The result sets the reference line that any later model must clear and tests whether global Pearson (still reported by many papers) is usable.

## Knowledge tested

- *Domain*: genetic interactions (synergy, suppression, saturation) in K562 differentiation programs; why doubles are mostly sub-additive in pseudobulk.
- *Technical*: pseudobulk deltas, held-out-combination CV, paired bootstrap, interaction-residual metric, excluding the perturbed genes from scoring.

## Design

- **Data**: Norman et al. 2019 K562 (scPerturb h5ad, Zenodo 7041849; 111,445 cells). Log1p of 1e4-normalised counts, top 5,000 expressed genes, pseudobulk per condition. 105 singles with ≥ 20 cells, 131 doubles whose two singles are both available.
- **Models**: control (no change), mean of training double deltas, additive (dA + dB), calibrated additive (per-gene scale and offset fitted on training doubles), kernel ridge on [dA+dB, |dA−dB|], shuffled (training double deltas assigned to random test pairs). These are lightweight stand-ins; **GEARS and CPA were not run** (no GNN or CPA stack here), so the claim covers simple learned combiners only.
- **Splits**: 5-fold CV over double perturbations × 5 repetitions; singles are always visible.
- **Scoring**: the two perturbed genes are removed before scoring (their own knockdown is trivially predicted from the singles). Top-20 DE genes chosen from the true delta (GEARS convention).
- **Pre-registration**: design fixed after a `--quick` pilot (2,000 genes, 1 repetition) that gave the same ordering.

## Metric and success criterion

Global Pearson (expression), delta Pearson (all genes), delta Pearson on top-20 DE, MSE on top-20 DE, interaction Pearson (corr of prediction − additive with truth − additive). Paired bootstrap 95% CI and Wilcoxon over pairs. H2 holds if the CI of (model − additive) on top-20 delta Pearson excludes 0 with mean ≥ 0.03.

## Results

Median over pairs (rep-averaged), 5,000 genes, 131 doubles:

| Method | Global | Delta | Delta top-20 | MSE top-20 | Interaction |
|---|---|---|---|---|---|
| control | 0.990 | 0.000 | 0.000 | 0.392 | 0.415 |
| mean | 0.994 | 0.696 | 0.789 | 0.222 | 0.416 |
| additive | 0.997 | 0.886 | 0.975 | 0.033 | n/a (0 by construction) |
| calibrated additive | 0.998 | 0.907 | 0.976 | 0.030 | 0.486 |
| kernel ridge | 0.998 | 0.890 | 0.967 | 0.045 | 0.586 |
| shuffled | 0.986 | 0.392 | 0.396 | 0.353 | 0.297 |

- Global Pearson spans 0.986–0.998 across all methods, including *no change* (0.990) and the shuffled control (0.986). Delta top-20 spans 0 to 0.98.
- Paired differences in top-20 delta Pearson: additive − mean +0.31 [0.25, 0.37]; calibrated − additive +0.001 [−0.002, 0.004]; kernel ridge − additive −0.039 [−0.058, −0.024]; additive − shuffled +0.60 [0.55, 0.64].
- Interaction Pearson: the control already scores 0.415, because doubles are systematically sub-additive (the residual correlates with −additive). Kernel ridge adds +0.17 over control and calibrated additive +0.07.

## Conclusion

- **Verdict**: H1 supported, H2 rejected.
- **What I learned**: (1) global Pearson is useless as a ranking metric: a no-change control scores 0.99. (2) On Norman, the additive baseline is already near the ceiling on the top-DE delta (0.975), unlike the mean baseline (0.79), so the "mean beats models" result of Replogle does not transfer: here single-perturbation information is the strong prior. (3) Learned combiners did not beat additive on the main metric; kernel ridge was worse (n = 131, 5,000 outputs), and only the interaction residual shows some learned signal (+0.17 over a systematic-shrinkage control). (4) Interaction metrics need the control as reference, since sub-additivity alone gives 0.4.
- **Caveats**: pseudobulk deltas (noise is averaged away), top-DE genes chosen from truth, 131 doubles from one cell line, and the two perturbed genes were excluded. No GEARS or CPA run.
- **Progress signal**: a harness that reports delta, top-DE delta and interaction residual with a no-change and shuffled control for any combinatorial model.
- **Next step**: E4.7-style test of whether any learned model recovers *synergistic* pairs specifically (stratify by interaction strength), and test GEARS proper.

## Learnings ledger

- Global Pearson ranges 0.986–0.998 over all methods including no change; never report it alone. (E4.6, *confirms* the Delta Gap note and E4.1's saturated-metric finding)
- On Norman doubles the additive baseline reaches top-20 delta Pearson 0.975 vs 0.79 for the mean; learned combiners (calibrated, kernel ridge) did not beat it. (E4.6, *new*)
- Interaction residual metric needs a systematic-shrinkage reference: the control alone scores 0.415. (E4.6, *new*)
