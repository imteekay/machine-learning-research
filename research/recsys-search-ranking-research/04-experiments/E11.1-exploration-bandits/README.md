# E11.1: Does exploration pay off? (bandits for a feed of perishable listings)

> **LEARNING PROTOTYPE ON SYNTHETIC DATA. Not evidence about real marketplaces.** Every number below is about a toy simulator whose assumptions I wrote myself. Purpose: understand how the bandit architectures work and what makes them differ.

- **Roadmap phase**: Phase 11, E11.1 "Does exploration pay off?" (roadmap line ~816)
- **Status**: pre-registered, then run (see Results)
- **Started / finished**: 2026-12-19 / 2026-12-19
- Notes: [LinUCB](../../02-paper-notes/linucb.md), [Thompson sampling empirical](../../02-paper-notes/thompson-sampling-empirical.md), [DropoutNet](../../02-paper-notes/dropoutnet.md)

## Hypothesis (all pre-registered before the full run)

- **H1 (stationary, Chapelle & Li-style)**: with a fixed set of listings, exploit-only is within 1 std of Thompson sampling. *Null/rejection*: |mean regret(greedy) - mean regret(TS)| > 1 pooled std (pooled std = sqrt((sd_g^2 + sd_ts^2)/2) of per-run cumulative regret).
- **H2 (dynamic, cold start)**: with retiring listings and new arrivals, TS and tuned UCB1 beat exploit-only. Rule per policy: paired mean regret difference vs greedy < 0, bootstrap 95% CI excludes 0, AND relative reduction >= 10% of greedy's mean regret. Supported if both TS and UCB1 pass; inconclusive if exactly one; rejected if none.
- **H3 (delay)**: TS degrades less than UCB1 when feedback is delayed. Degradation = per-seed regret(delay 15) - regret(delay 0) in the dynamic world. Supported if the 95% bootstrap CI of [degradation(TS) - degradation(UCB1)] lies entirely below 0.
- **H4 (replay)**: offline replay on a uniform-random log is unbiased and its error variance grows with candidate-set size K at fixed log size. Supported if |bias| < 2 SE at every K in {2,5,10,20,50,100}, std(K=100)/std(K=10) >= 1.8, and std is non-decreasing in K (10% tolerance per step).
- **H5 (content cold-start prior)**: TS with a feature-regression prior (DropoutNet idea, simplified) beats plain TS: paired regret difference CI < 0 AND paired time-to-detect-good-new-listing difference CI < 0 (dynamic, delay 0).
- **H6 (hybrid features)**: LinUCB-hybrid beats LinUCB-disjoint in regret (paired CI < 0, dynamic, delay 0).

## Why it matters

If exploration does not pay in a stationary world but does with churn, the right place for exploration budget in a perishable-inventory feed is the new-listing path, not global epsilon. Replay variance tells how much random-logged traffic is needed to evaluate a policy offline. This is a mechanism study, not a decision for production.

## Knowledge tested

- *Domain*: perishable inventory, cold start, shared/limited demand, delayed conversions.
- *Technical*: explore/exploit, posterior sampling vs optimism, contextual (disjoint/hybrid) linear bandits, off-policy replay estimator.

## Design

- **World** (`world.py`): K=20 live slots, 10 users/round, T=300 rounds. Bernoulli clicks, logit p = -2.2 + q_a + x.Wz (q_a = 0.8 w.z_a + N(0,0.7^2) idiosyncratic). Dynamic: geometric lifetime (mean 40), slot refilled instantly by a new listing. Stationary: same K listings forever. Shared demand: per-round value = min(4, sum over listings of min(conversions, 2)), so piling users on one listing wastes exposure. Feedback delay 0 / 3 / 15 rounds (delay 0 = available next round; decisions within a round are a batch). Feedback for retired listings is dropped.
- **Arms/policies** (`policies.py`): random (control), oracle (argmax true p), greedy (Beta(1,9) posterior mean), epsilon-greedy, UCB1, Thompson (Beta(1,9)), TS+content prior (n0=10), LinUCB disjoint, LinUCB hybrid. eps in {0.02,0.05,0.1}, UCB c in {0.1,0.3,1}, LinUCB alpha in {0.1,0.3,1} chosen on **separate tuning seeds 10000-10019** (dynamic, delay 0), then frozen for all settings. Non-contextual policies ignore user features by design.
- **Seeds**: final evaluation seeds 0..99 (100 runs per setting, common random numbers: all policies see the identical world per seed). Replay: 200 replications per K, T_LOG=2000 logs.
- **Metrics**: cumulative capped value ("reward"); pseudo-regret = sum over impressions of (max_k p - p_chosen), contextual oracle; share of conversions from new listings (age <= 10 rounds); time-to-detect good new listings (good = mean p >= 0.18; detected = gets >=2 of 10 impressions in a round; censored at lifetime); mean +- std and paired bootstrap 95% CI.
- **Transparency**: before writing this README I ran the 6-seed `--quick` smoke mode and glanced at its output (it showed TS beating greedy even in the stationary world). Hypotheses and thresholds above were set from my plan, not tuned to it, but H1 was made with that smoke result in view, so treat it as lightly contaminated.

## Results

Full run: 100 seeds per setting, 107 s on CPU, `results/results.json`, `results/summary.png`, log `results/run_log.txt`. Tuned on separate seeds: eps=0.05, UCB c=0.1, LinUCB-disjoint alpha=0.3, LinUCB-hybrid alpha=0.1. Regret = pseudo-regret vs the contextual oracle (3000 impressions per run). Mean +- std across runs.

| Policy | Stationary regret | Dynamic d0 regret | Dyn d0 value | Dyn d0 new-listing share of conversions | Dyn d0 time-to-detect (rounds, detected frac) | Dyn d15 regret |
|---|---|---|---|---|---|---|
| random | 1536 +- 258 | 1551 +- 201 | 576 | 0.27 | 8.6 (0.85) | 1551 |
| oracle | 0 | 0 | 1115 | 0.27 | 18.2 (0.58) | 0 |
| greedy | 865 +- 415 | 1004 +- 220 | 542 | 0.08 | 33.5 (0.17) | 1093 +- 200 |
| eps-greedy | 808 +- 325 | 969 +- 208 | 573 | 0.07 | 34.0 (0.16) | 1070 +- 178 |
| UCB1 | 573 +- 225 | 1102 +- 135 | 466 | 0.48 | 0.6 (0.99) | 1553 +- 231 |
| Thompson | 550 +- 223 | 788 +- 192 | 682 | 0.10 | 24.9 (0.42) | 1028 +- 153 |
| TS + content prior | 550 +- 223 (identical to TS) | 713 +- 238 | 801 | 0.29 | 13.0 (0.70) | 885 +- 190 |
| LinUCB disjoint | 152 +- 59 | 467 +- 73 | 976 | 0.27 | 10.6 (0.76) | 848 +- 98 |
| LinUCB hybrid | 135 +- 86 | 227 +- 48 | 1053 | 0.26 | 16.8 (0.61) | 491 +- 119 |

Verdicts against the pre-set rules:

- **H1: supported, narrowly.** |865 - 550| = 314 vs pooled std 333, i.e. 0.94 std. But the paired CI of the difference excludes 0 (TS better by 314, CI [-388,-242]), so "within 1 std" is true only because run-to-run spread is large. Caveat: written with the smoke result in view (see Design).
- **H2: inconclusive (exactly one of two passes).** TS vs greedy: -216 regret, CI [-263,-168], 21.5% reduction: pass. Tuned UCB1 vs greedy: +98 regret (worse), CI [+57,+138]: fail. Eps-greedy was not significantly different from greedy (-35, CI [-81,+9]).
- **H3: supported.** Delay 0 to 15 raises regret by TS 240 (CI [218,262]) vs UCB1 451 ([410,488]); difference -211, CI [-246,-176]. Greedy degrades least (89) since it was already not exploring.
- **H4: supported.** |bias| < 2 SE at every K (e.g. K=100: -0.0048 vs SE 0.0056). Error std: K=2 0.013, 5 0.026, 10 0.032, 20 0.046, 50 0.063, 100 0.079 (ratio K100/K10 = 2.5; monotone). Matched events = T/K (1000 down to 20 at T=2000).
- **H5: supported.** TS+prior vs TS: regret -75 (CI [-96,-53]); time-to-detect -11.8 rounds (CI [-13.0,-10.7]); new-listing conversion share 0.10 to 0.29.
- **H6: supported.** Hybrid vs disjoint: regret -240 (CI [-253,-227]).

Deviations / honest notes:
- Non-contextual policies are compared against a contextual oracle, so their regret contains an irreducible floor; LinUCB's large advantage mostly reflects that it uses the user features (which the simulator makes valuable), not better exploration. TS vs LinUCB is NOT an exploration comparison.
- TS+prior equals TS exactly in the stationary world: the regression is only refit when a listing is born, and in that world nothing is ever born after t=0 (so the prior stays at the 0.10 default). This is a design property, not a bug.
- UCB1's failure is partly implementation-specific: untried listings get an infinite bonus, so every new listing is force-fed traffic (new-listing share 0.48 to 0.83) and, with delayed feedback, keeps looking untried for the whole delay. A tuned/capped bonus for new arms might fix this; not tested.
- Delay-0 means feedback only after the round's 10 users are served (batch), so even delay 0 hurts deterministic policies.

## Conclusion

- **Verdict**: H1 supported (narrow), H2 inconclusive, H3 supported, H4 supported, H5 supported, H6 supported.
- **What I learned**: see below.
- **Progress signal met?**: partly. Exploration pays off with churn (TS, and especially feature-sharing models), but "UCB1 beats exploit-only" failed in this setup.
- **Next step**: test a UCB variant with capped new-arm bonus; replace the contextual-vs-non-contextual confound with a contextual-greedy baseline (ridge, alpha=0) to isolate the exploration term of LinUCB.

## What this taught me about the architecture

```
   new listing ──► prior (flat Beta | content regression z->CTR | shared beta in hybrid LinUCB)
        │                         how good is it BEFORE any traffic?   (cold-start prior)
        ▼
   posterior / confidence set  ◄── delayed feedback queue (stale until it arrives)
        │                         how unsure am I?                      (exploration bonus)
        ▼
   action rule: greedy (ignore uncertainty) | UCB (deterministic optimism) | TS (random draw)
        │                         batch of users: do they all pick the same listing?
        ▼
   shared demand cap: concentrated exposure is wasted -> diversification has direct value
```

- The cold-start prior mattered more than the action rule: content prior (+TS) and shared-beta hybrid both cut time-to-detect and raised new-listing conversion share.
- Randomised rules (TS) spread a batch across listings; deterministic ones (UCB, greedy) pile onto one, which interacts badly with delay and the demand cap.
- The offline replay estimator is unbiased but data-hungry: only 1/K of random logs match, so error std scales roughly sqrt(K).
- (my take) These are toy-world results; the paper-level claims (Chapelle & Li on real ads) are not tested here.
