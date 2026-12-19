# E9.1 / E9.2: Does interference hide a real effect? (two-sided market simulator)

> **Learning prototype on synthetic data, not evidence about real marketplaces.** Written to learn how SUTVA violations bias marketplace A/B tests. README pre-registered before the first run; Results are filled in afterwards.

- **Roadmap phase**: [Phase 9](../../00-plan/roadmap.md) (E9.1, plus the interleaving flavour of E9.2)
- **Status**: done (see Results)
- **Started / finished**: 2026-12-19 / 2026-12-19

Notes used: [Johari et al.](../../02-paper-notes/johari-two-sided-experiments.md), [CUPED](../../02-paper-notes/cuped.md), [Chapelle interleaving](../../02-paper-notes/chapelle-interleaving.md).

## Hypotheses (pre-registered)

Quantities: GTE = (matches in ALL-treatment world minus matches in ALL-control world) / number of users, i.e. global effect on matches per user. relbias = (mean estimate - GTE) / GTE. GTE is estimated as the mean of paired all-treat minus all-control over 400 separate truth worlds per regime (seeds disjoint from experiment replications).

- **H1 (customer-side, CR)**: supply-constrained: relbias >= +25%. Demand-constrained: |relbias| < 10%. (Johari: CR biased when supply-constrained, unbiased when demand-constrained.)
- **H2 (listing-side, LR)**: demand-constrained: |relbias| >= 25%. Supply-constrained: |relbias| < 10%. (my take: the supply-constrained half is the shakier one; Johari flag it as choice-model sensitive. Here listings are non-replenishing, which the paper's model is not.)
- **H3 (geo-cluster, cluster = city, no cross-city interference by construction)**: |relbias| < 10% in both regimes, and in the supply regime cluster |bias| < CR |bias|. Variance expected higher (24 clusters).
- **H4 (CUPED on CR)**: SD of the estimate reduced by >= 15% vs plain CR, and |bias_CUPED - bias_CR| < 5% of |GTE| (variance reduction, not bias correction), in both regimes.
- **H5 (team-draft interleaving, E9.2 flavour)**: statistic = (bookings credited to treatment team - to control team) / users. Sign agrees with GTE and the 95% CI is above 0 in >= 80% of replications in both regimes; but magnitude is not faithful: ratio (mean interleave stat / GTE) differs by a factor >= 1.5 between regimes.
- **Null**: estimators are all within 10% relbias of GTE in both regimes (interference does not matter) / interleave ratio is regime-invariant.
- **CI coverage** (descriptive, no threshold, but I expect nominal 95% only where bias is small): reported for CR, LR, cluster, CUPED.

## Why it matters

If a correct ranker is judged by a naive A/B in a tight-supply market (housing: non-replenishing, location-clustered), the measured effect can be badly off. Result decides whether to prefer listing-side or geo-cluster designs and how to read interleaving. If H1-H3 fail, the toy says interference is second-order for this kind of ranker.

## Design

- **Market**: 24 cities (no cross-city competition). City c has L_c listings (capacity 1, non-replenishing: gone once booked) and U_c users, L_c and U_c = base * lognormal(0, 0.3). Users and listings have latent vectors (d=4); true utility u_ij = p_i . q_j / 2 (std ~1). Users arrive sequentially (10 rounds, random order) and each sees top K=3 available listings of their city under their ranker. They book the best-true-utility shown listing if u > tau_i (tau_i ~ N(0.8, 0.4)), else leave. Outcome Y_i = booked.
- **Rankers**: score = u + sigma * noise. Control sigma=1.5, treatment sigma=0.3 (a better-matching score). Parameters fixed a priori, not tuned.
- **Regimes**: demand-constrained base L=60, U=15 per city; supply-constrained base L=8, U=60 per city.
- **Worlds are paired**: utilities and ranker noise are fixed per world, so all-control and all-treat runs are deterministic given the world.
- **Estimators** on one split experiment per replication (each uses its own run of the market): CR (Bernoulli 0.5 per user, difference in means, Welch CI), LR (Bernoulli 0.5 per listing; users see a ranking where each listing's score noise depends on its arm; difference in booking rate, rescaled by L/U to per-user effect), Cluster (half the cities treated, ratio estimator with cluster-linearized SE, t on 22 df), CUPED-CR (pre-period covariate X = tau_i + N(0, 0.3), a pre-treatment proxy of propensity; theta = cov(Y,X)/var(X)), Interleave (team-draft, K=3, both rankers in the same page; credit to the team of the booked listing; user-level t CI).
- **Replications**: 200 per regime (seeds `default_rng([20261219, regime, rep])`), plus 400 truth worlds per regime (seed stream 99). Results are mean estimate, bias, RMSE, SD, coverage of 95% CI vs GTE, with MC SE.
- **Baselines/controls**: ALL-control vs ALL-treat is the ground truth; A/A check (both arms control, CR) must show |mean| within 3 MC SE of 0.
- **Code**: this directory, see [CODE.md](CODE.md).

## Metric and success criterion

Per-hypothesis thresholds above. Verdict per hypothesis: supported if all of its clauses hold, rejected if the headline clause fails, inconclusive if the |bias| is within 2 MC SE of the threshold.

## Results

200 replications per regime, 400 truth worlds, 17.7 s total. Machine-readable: `results/results.json` (all three regimes), `results/results_prereg_2regimes.json` (the first run, only demand and supply; identical numbers for those two), figure `results/estimates.png`. Bias is in matches per user; MC SE of the mean estimate in brackets.

| regime | GTE | estimator | bias (MC SE) | RMSE | CI coverage |
|---|---|---|---|---|---|
| demand (60 listings, 15 users/city) | 0.1300 | CR | +0.0150 (0.0024), +12% | 0.037 | 0.96 |
| | | LR | -0.610 (0.006), -469% | 0.616 | 0.00 |
| | | Cluster | -0.0051 (0.0030), -4% | 0.043 | 0.92 |
| | | CUPED | +0.0156 (0.0024), +12% | 0.037 | 0.95 |
| | | Interleave stat | 0.699 mean, 5.4x GTE | - | - |
| supply, extreme (8 listings, 60 users/city) | 0.0001 | CR | +0.0099 (0.0013) | 0.020 | 0.91 |
| | | LR | -0.0001 (0.0001) | 0.0018 | 0.76 |
| | | Cluster | -0.0038 (0.0017) | 0.024 | 0.96 |
| | | CUPED | +0.0103 (0.0012) | 0.020 | 0.90 |
| | | Interleave stat | 0.054 mean | - | - |
| tight, **post hoc** (8 listings, 10 users/city) | 0.0282 | CR | +0.0258 (0.0045), +92% | 0.069 | 0.93 |
| | | LR | +0.0073 (0.0036), +26% | 0.051 | 0.95 |
| | | Cluster | +0.0043 (0.0047), +15% | 0.066 | 0.94 |
| | | CUPED | +0.0248 (0.0045), +88% | 0.068 | 0.93 |
| | | Interleave stat | 0.244 mean, 8.7x GTE | - | - |

A/A check (CR with both arms control): means -0.003, +0.002, -0.003, all within 1 MC SE of 0.

**Deviation / post hoc**: in the pre-registered supply regime every listing is booked in both worlds, so GTE is about 0 (0.0001) and relative bias is undefined. I added the "tight" regime (8 listings, 10 users per city, chosen after a 30-world scan of the supply/demand ratio to find one with a small positive GTE) post hoc. Verdicts for the supply clauses use the absolute bias in the extreme regime and relative bias in the tight regime. Also post hoc: the LR result shows my "treatment" changes exposure, not only match quality (see below).

## Conclusion

Verdicts against the pre-set rules:

- **H1 (CR)**: partly supported, partly rejected. CR is clearly biased upward when supply is scarce (extreme: +0.0099 against a true effect of 0.0001, 8 MC SE; tight: +92%). But in the demand regime the bias is +12%, above my 10% bound (0.0150 vs the 0.0130 bound, about 1 MC SE away): **inconclusive** on that clause. Competition is not zero even with 4 listings per user.
- **H2 (LR)**: demand half **supported, and much stronger than predicted** (-469%, wrong sign, coverage 0). Supply half: extreme regime unbiased (-0.0001) but tight regime +26% (2 MC SE above zero but over the 10% bound): **rejected** for the "unbiased in supply" clause, as flagged as risky in the notes.
- **H3 (cluster)**: bias within noise in all three regimes (-4%, absolute -0.0038 at 2.3 SE, +15% at 0.9 SE) and below CR's bias in the supply regimes; relative bias in tight (+15%) misses the 10% bound by point estimate but is not distinguishable from 0: **inconclusive/mostly supported**. RMSE is higher than CR in demand (0.043 vs 0.037) and lower in tight (0.066 vs 0.069), the expected variance cost.
- **H4 (CUPED)**: **rejected**. Bias unchanged (as predicted) but SD fell only 1% (0.0336 to 0.0333), far below the 15% rule. (my take: the pre-period proxy, tau plus noise, explains little of a binary outcome driven by listing availability; I did not measure the correlation.)
- **H5 (interleaving)**: **supported**. Positive CI in 100% of replications in all regimes; ratio to GTE is 5.4 in demand and 8.7 in tight (factor 1.6, over the 1.5 bound), and 515x in the extreme supply regime where the real effect is nil. Interleaving says "better ranker" but not "more matches".

Coverage: nominal (0.92 to 0.96) where bias is small; LR covers 0% in demand and 76% in extreme supply (SE tiny because the true effect is nearly 0 and a handful of listings stay unbooked).

### What this taught me about the architecture

```
user arrives -> ranker (arm decides noise) -> top-3 of AVAILABLE listings -> user books best if u > tau -> listing leaves
                      ^                                                                                  |
                      +------------------------ shared, shrinking inventory <---------------------------+
```

- Interference is the shared inventory pool: a treated user's booking removes a listing from control users. The split-experiment's control arm therefore sees a market made worse by the treatment arm, inflating the contrast (CR upward bias; largest when listings are scarce; (paper) direction agrees).
- Under scarcity the capacity ceiling caps the global effect (extreme supply: GTE about 0 because all listings are booked anyway), while the user-side contrast still shows a spurious gain. A ranker can only reallocate, not create, matches there.
- Listing-side randomization is not a mirror image here. Making only some listings "accurately scored" changes how often they are shown (noisy scores spread control listings into the top slots more), which confounds the per-listing booking rate, and the rate rescaling by L/U amplifies it. This is specific to my toy's noise-based treatment and I did not test a cleaner listing-side treatment.
- City clusters work because competition stays inside a city, at the cost of 24-unit variance. CUPED cannot help with bias, and here barely helped with variance. Interleaving is highly sensitive (every user sees both rankers) but measures preference, not outcome.

Caveats: synthetic, 24 cities, non-replenishing listings (unlike Johari's model), a single ranker-noise definition of "treatment", one page size, no ranker interaction with the user's own behavior; magnitudes are toy-specific. Progress signal (predict when bias is largest): partly met; bias is largest when supply is tight for CR and when listings are plentiful for LR.
