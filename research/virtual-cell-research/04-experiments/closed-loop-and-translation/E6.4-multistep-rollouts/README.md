# E6.4: Is the world model stable over multi-step rollouts?

- **Roadmap phase**: [Phase 6](../../../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) · Hypothesis ladder rung: 6
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30

## Hypothesis

- **H**: on a real perturbation time course (Perturb-Multiome, GSE274113: TF knockouts at days 7, 9, 11 and 14 of erythroid differentiation), a latent-prediction (JEPA-style) world model rolled out in its latent space keeps a lower energy distance to the observed populations at horizon 3 (day 14) than a one-step generative map applied recursively in expression space, and its error grows less from horizon 1 to horizon 3, for held-out knockouts given only their day-7 cells. *Null*: error compounds equally.

## Why it moves the research forward

"Watch the cascading effects" needs rollouts, not endpoints. This tests whether a virtual cell can simulate time and whether predicting in a latent space helps, before any Phase 6 clinical use. If latent rollouts are not better, the time-aware design should favour direct multi-horizon prediction or conditioning on measured intermediate time points.

## Knowledge tested

- *Domain*: erythroid differentiation order (progenitor programs fall, haemoglobin and heme programs rise), TF knockouts altering the speed of differentiation, why time and batch are confounded here (one replicate per day).
- *Technical*: world models (JEPA with an EMA target encoder and a variance term to avoid collapse), compounding error in autoregressive rollouts, optimal-transport pairing of unpaired time points, energy distance per horizon, held-out perturbation CV.

## Design

- **Data**: the four replicates of GSE274113 prepared in [E3.3](../../multiomics-chromatin/E3.3-chromatin-predicts-response/) (reads `../E3.3-chromatin-predicts-response/data/`; RNA only, 4,008 genes): rep4 = day 7, rep8 = day 9, rep10 = day 11, rep16 = day 14. Latent space: PCA-20 of log-CP10k fitted on training cells. **Confound**: each day is one replicate, so day shift and replicate batch are inseparable.
- **Pairs**: unpaired cells are matched across consecutive days with exact optimal transport (500 vs 500 cells per perturbation and step, squared Euclidean cost in PCA space). Steps: 7→9, 9→11, 11→14. Both models are trained on these one-step pairs only (no direct multi-horizon pairs were used).
- **Condition**: the perturbation's observed day-7 shift (mean KO − mean NT at day 7, PCA-20), so a held-out knockout is represented by its first observation.
- **Models**: (A) one-step map in PCA space, MLP (z, shift, step) → z', regression to OT targets plus Gaussian residual noise, applied recursively; (B) JEPA-style world model: encoder ψ (EMA target encoder, variance regulariser), predictor in latent space conditioned on shift and step, trained on one-step OT pairs, rolled out recursively *in latent space* and decoded once with a ridge decoder; baselines: persistence (no change) and NT shift (day-7 cells moved by the NT population's mean displacement per step).
- **Splits**: 5 folds, each holding out 4 of the 19 TF knockouts entirely (all days); NT and the other TFs train. Evaluated on all 19.
- **Code**: package `rollout_mini`; synthetic test with a known dynamical system.

## Metric and success criterion (set before running)

Unbiased energy distance in PCA-20 between the rolled-out population (500 cells) and the observed one at horizons 1, 2, 3 (days 9, 11, 14), per held-out TF. H holds if, at horizon 3, JEPA rollouts have lower energy distance than the recursive one-step model (paired Wilcoxon over the 19 TFs, p < 0.05) *and* the growth ratio E(3)/E(1) is smaller for JEPA (paired p < 0.05). Reported: both against persistence and NT-shift; Pearson of the predicted vs observed mean gene change from day 7 at each horizon (do rollouts recover the known temporal order of programs).

## Results

19 TFs held out in 5 folds (4 per fold), 2 training seeds per model, 500 cells per population, median over TFs (`results/per_tf_horizon.csv`, `summary.json`). Energy distance in PCA-20 (the distance between the day-7 and day-14 NT populations, i.e. persistence at h3, is 37.5):

| Model | E-dist h1 (day 9) | h2 (day 11) | h3 (day 14) | growth E3/E1 | KO-specific gene r (h1 / h2 / h3) |
|---|---|---|---|---|---|
| persistence (no change) | 4.63 | 12.43 | 37.53 | 8.1 | 0.11 / 0.26 / −0.35 |
| NT shift (generic dynamics) | 0.275 | 0.730 | 1.583 | 5.6 | 0.77 / 0.46 / 0.09 |
| **one-step map, recursive** | **0.113** | **0.244** | **0.396** | 4.5 | 0.63 / 0.34 / **0.39** |
| JEPA latent rollout | 0.829 | 2.834 | 8.313 | 9.9 | 0.33 / 0.22 / −0.21 |

- **Pre-registered test**: at h3, JEPA is better than the recursive one-step map in 0 of 19 TFs (median difference one-step − JEPA = −7.9, Wilcoxon p = 4e-6, i.e. JEPA is worse); the growth ratio is larger for JEPA (1 of 19 smaller; p = 1e-4, wrong direction). **H rejected.**
- **One-step vs generic dynamics**: the recursive one-step map beats the NT-shift baseline at h3 in 19 of 19 TFs (median skill 0.76 = 1 − E_model/E_NT-shift, p = 4e-6) and keeps KO-specific gene-level correlation at h3 (0.39 vs 0.09 for NT shift; the day-7 KO shift persists in the NT-shift baseline, which is why it is better at h1: 0.77 vs 0.63).
- **JEPA diagnosis**: the latent model has a reconstruction floor, not only compounding error: encode then decode of the day-7 cells alone gives an energy distance of 0.71, above the whole error of the one-step map at every horizon. On top of it, error grows 3.4× from h1 to h2 and 2.9× from h2 to h3.
- **Temporal programs**: the mean gene change from day 7 correlates 0.99 with the observed one for every model except persistence (0.92 to 0.96 for JEPA), because the shared differentiation program dominates; the KO-specific correlation above is the informative number.

Deviations and limits: each day is one replicate, so time and batch are confounded (all models learn the NT displacement between replicates); the JEPA is a small untuned MLP with a ridge decoder (no reconstruction loss), so the result is about this implementation, not about JEPA world models in general; 3 time steps only; PCA-20 loses cell-type detail; 19 TFs with small effects (Cohen d ≤ 0.5 in E3.3).

## Conclusion

- **Verdict**: H rejected: the latent JEPA rollout was worse than a recursive one-step map at every horizon and its error compounded faster.
- **What I learned**: (1) A simple OT-trained one-step map rolled out recursively is a strong world-model baseline: error grows 3.5× over 3 steps while staying 4× below generic-dynamics prediction at day 14 and keeping KO-specific signal. (2) Latent-space prediction without a reconstruction objective pays a decoding floor that can exceed the whole rollout error; any JEPA comparison must report the decode-encode floor and evaluate in the latent space too. (3) Generic dynamics dominate the gene-level change (r = 0.99), so a rollout must be scored on the KO-specific part (relative to NT at the same day) and with a distributional metric; E-distance separated the models where the mean-change correlation did not. (4) Conditioning on the first observation of the perturbed population (day-7 shift) is enough for a held-out knockout to be rolled out without a perturbation embedding.
- **Progress signal met?** Partly: the rollout harness (OT pairs, recursive or latent rollouts, per-horizon E-distance, NT-shift and persistence baselines, a floor diagnostic) is ready; it answers "can the virtual cell simulate time" with a yes for the simple recursive map and a not-yet for JEPA.
- **Next step**: add a reconstruction loss or rollout in the observation space for the JEPA, train with multi-step (curriculum) rollouts, replace PCA with a count decoder, use data with several replicates per day so batch and time separate, and score ordering of immediate-early vs late programs with known marker genes.
