# E6.5: Can a cross-line prior choose which perturbations to run next?

- **Roadmap phase**: [Phase 6](../../../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) · Hypothesis ladder rung: 6
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Driving paper notes**: [ITERPERT](../../../02-paper-notes/iterpert-active-learning-perturb-seq.md), [PertAdapt closing the loop](../../../02-paper-notes/pertadapt-closing-the-loop.md), [DrugReflector active learning](../../../02-paper-notes/active-learning-drugreflector.md)

## Hypothesis

- **H**: choosing perturbations by posterior variance of a kernel model whose prior is the same perturbation's profile in *another* cell line (RPE1) reaches the final accuracy of random selection with ≤ 50% of the labels, and the gain disappears when the prior is shuffled across perturbations. *Null*: no label saving over random, or the saving survives a shuffled prior.

## Why it moves the research forward

Closed-loop virtual cells (Phase 6) need to decide which experiment to run next. ITERPERT reports about a third of the perturbations for comparable accuracy using multi-modal priors. This is a minimal test with a prior that needs no model training (another context's measured profile), plus the negative control the paper's setting suggests: if a shuffled prior also helps, the "prior" is not what is being exploited. E6.3 tested active learning for drug ranking; this tests it for response-profile prediction.

## Knowledge tested

- *Domain*: why essential-gene complexes (ribosome, proteasome, mediator) give redundant profiles, and how much of a knockout's effect transfers across cell lines.
- *Technical*: GP posterior variance, batch-greedy selection, k-center / diversity, learning curves with seeds, shuffled-prior control.

## Design

- **Data**: Replogle 2022 K562 genome-wide and RPE1 essential-screen pseudobulk (as in E4.4). Perturbations that are active in both lines: 1,374 (top-2,000 variance genes). Target Y: K562 response profile. Prior F: the RPE1 profile of the same perturbation.
- **Model**: GP / kernel ridge posterior mean with an RBF kernel on standardised F (median-heuristic bandwidth, noise 0.1). Evaluation always uses the real prior kernel; only the *selection* kernel is ablated.
- **Strategies**: random; variance (batch-greedy max posterior variance); k-center (farthest first in kernel distance); variance with a shuffled prior kernel (control).
- **Protocol**: fixed random 25% test set per seed; 50 random initial labels, +50 per round to 600; 5 seeds.
- **Pre-registration**: design fixed after a 2-seed `--quick` pilot (budget to 300) in which variance beat random by +0.05.

## Metric and success criterion

Held-out centered Pearson (prediction and truth centered on the labelled-set mean), median over test perturbations. Success: the smallest labelled-set size at which a strategy's mean curve reaches random's final value (600 labels) is ≤ 300, and the shuffled-prior strategy does not.

## Results

Mean held-out centered Pearson (5 seeds):

| Labels | random | variance | k-center | variance, shuffled prior |
|---|---|---|---|---|
| 50 | 0.389 | 0.389 | 0.389 | 0.389 |
| 150 | 0.464 | 0.530 | 0.517 | 0.454 |
| 300 | 0.503 | 0.558 | 0.555 | 0.504 |
| 600 | 0.533 | 0.591 | 0.582 | 0.547 |

- Labels needed to match random's final accuracy (0.533): variance 200, k-center 200, shuffled prior 500, random 550 (the first grid point at or above 0.533).
- Variance − random: +0.066 at 150 labels and +0.055 at 300; positive in 5 of 5 seeds at both budgets (range +0.02 to +0.105). Shuffled prior − random: −0.010 at 150 and +0.001 at 300 (mixed signs).

## Conclusion

- **Verdict**: H supported. Variance selection needs about 36% of the labels random does (200 vs 550); the saving disappears with a shuffled prior.
- **What I learned**: (1) the saving comes from the prior's geometry, not from the strategy: the shuffled-prior control is at random's level. (2) A plain diversity rule (k-center) does as well as posterior variance, so most of the gain is *coverage* of redundant perturbation clusters (essential complexes), not calibrated uncertainty. (3) Gains persist but shrink with budget (+0.066 → +0.055 → about +0.06 at 600), consistent with the ceiling of this kernel model (about 0.59). (4) A measured profile from another cell line is a usable prior with no model training, which matters for a closed loop that must start before any model exists.
- **Caveats**: the test set is the same distribution as the pool (random perturbations), not a hard OOD set; one pair of cell lines; essential-gene screens only; pseudobulk; no batch-effect or cost model; ITERPERT's multi-kernel prior was not reproduced.
- **Progress signal**: a label-efficiency curve harness (strategy × prior, shuffled control) for any selection policy.
- **Next step**: test on the Perturb-multiome or an OOD-by-function test set, where coverage of clusters cannot help.

## Learnings ledger

- Posterior-variance selection with a cross-cell-line prior (RPE1 profile) reaches random's accuracy with 200 labels instead of 550 on K562 (centered Pearson 0.53); a shuffled prior gives no gain. (E6.5, *new*; directionally matches ITERPERT)
- K-center diversity matches posterior variance (200 labels), so coverage of redundant response clusters, not uncertainty calibration, drives the saving. (E6.5, *new*)
