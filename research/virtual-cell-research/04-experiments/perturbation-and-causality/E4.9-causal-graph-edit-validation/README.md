# E4.9: Can independent intervention evidence improve graph repair?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction)
- **Status**: done; hypothesis not supported
- **Pre-registered and run**: 2026-12-09
- **Motivation**: [CELLens](../../../02-paper-notes/cellens.md) uses simulated responses to guide edits. Does independent evidence select edits that transfer to unseen targets?

## Hypothesis

**H:** Ranking edits using validation interventions reduces held-out intervention-effect RMSE by at least 10% versus ranking by observational validation fit, with positive paired evidence and lower error than leaving the graph unchanged. **Null:** This improvement does not clear the pre-specified bar.

## Design and architecture

- **Data:** Abstract eight-node linear Gaussian structural causal models, with a randomized topological ordering, edge probability 0.30 and at least five edges. Edge weights have random signs and magnitudes uniform on [0.4, 1.0]; independent Gaussian disturbances have standard deviations uniform on [0.7, 1.3]. No biological inputs, external data or trainable deep models. For each graph, remove one true edge and add one initially absent edge chosen uniformly from acyclic candidates.
- **Model:** Fit each node by ordinary least squares on its proposed parents, with an intercept and Gaussian residual variance, using 256 observational training draws. Predict the mean intervention effect by replacing the target equation with a clamp at its fitted observational mean +1 or −1, then propagating the change in topological order.
- **Splits:** 256 independent observational validation draws; four randomly assigned intervention targets for edit selection and four for final testing. Ground-truth outcomes come from the data-generating SCM, not the fitted candidate. In each split generate a fresh 512-draw control and 512 independent draws per target and clamp sign. Intervention effects are treated-minus-control means relative to a clamp of ±1 around the generator's zero mean. Test observations are generated after edit selection; ground-truth edges never enter ranking.
- **Edit arms:** Validation intervention-effect RMSE, observational Gaussian negative log-likelihood, and seeded random selection. Each chooses two successive single-edge additions or deletions from the same initial graph under the same acyclicity and no-repeat rules; reachable candidates can diverge after the first edit. Two edits are mandatory, making this a ranking test, not a test of when to stop editing. References: unchanged graph and the known graph fitted on the same observational sample.
- **Runs:** Smoke seeds 0–7; confirmatory seeds 1000–1159, one independent graph per seed. Use fixed seed 4909 and 10,000 paired graph bootstrap draws. Keep smoke and confirmatory artifacts separate.

## Metric and decision

- **Primary:** For each graph and arm compute RMSE over all final target, sign and response-node tuples, omitting the directly clamped variable. Average graph RMSEs with equal weight. Relative improvement = `(mean observational RMSE − mean intervention RMSE) / mean observational RMSE`.
- **Support rule:** Relative improvement ≥ 10%, the paired percentile 95% bootstrap interval for the mean absolute RMSE reduction excludes zero on the positive side, and the intervention arm beats the unchanged graph on mean RMSE. If the support rule fails, report “not supported” when the upper end of the paired relative-improvement interval is below 10%, and “inconclusive” otherwise.
- **Diagnostics:** Structural Hamming distance, with a reversal counted as one operation, and edit precision (fraction of selected directed toggles in the symmetric difference between the starting and true graphs). These do not enter the decision rule.

## Results

**Confirmatory run (160 graphs):** Mean held-out effect RMSE, structural Hamming distance, and edit precision:

- **Observational ranking:** 0.0941 RMSE, 1.788 distance, 52.5% precision.
- **Intervention ranking:** 0.1240 RMSE, 2.313 distance, 41.9% precision.
- **Random edits:** 0.1480 RMSE, 3.806 distance, 4.1% precision.
- **Unchanged graph:** 0.1327 RMSE, 1.994 distance.
- **Known graph, fitted on the same training data:** 0.0836 RMSE, 0 distance.

Intervention ranking improved RMSE by 6.6% over no edits, but its relative reduction versus observational ranking was **−31.8%** (paired 95% CI −43.6% to −20.8%; absolute reduction −0.0299, 95% CI −0.0399 to −0.0202). It also left the graph structurally farther from truth than no edits despite lowering predictive error.

**Verdict: H not supported.** The observational arm was the stronger selector in this setup. Independent intervention outcomes are still useful for *evaluation*, even when they are not the best *selection* signal.

**Limits and next test.** The benchmark assumes observed variables, independent noise, linear mechanisms and perfect clamps. Only four intervention targets inform edit ranking, and edits are mandatory. The design does not isolate whether target coverage, sampling noise, the scoring rule, or greedy search drove the result. A follow-up should vary target coverage and replicate count and include a no-edit option before making broader claims. This is not a test of CELLens usability, membership edits, mechanistic validity or prediction in rice.

**Reproducibility:** Five unit tests passed; the pilot used 8 separate graphs and did not inform changes to the protocol. The confirmatory computation took 1.694 s on an arm64 Mac CPU with Python 3.9.12 and NumPy 2.0.2. See [commands](CODE.md), [confirmatory summary](results/confirmatory/summary.json), [per-graph results](results/confirmatory/per_graph.csv), and [pilot summary](results/pilot/summary.json).

## Learnings ledger

- Hold out intervention targets even when ranking candidates with intervention data; gains on validation conditions are not evidence of transfer.
- Keep an observational edit-selection baseline. Under this sparse target split it outperformed intervention ranking on both held-out prediction and structural recovery.
- Report predictive and structural outcomes separately: intervention ranking beat the unchanged graph on RMSE while increasing structural error.
