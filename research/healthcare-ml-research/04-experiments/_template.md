# EX.Y: <question as a short title>

> Copy this file to `04-experiments/EX.Y-short-slug/README.md` (`X` = roadmap phase, `Y` = experiment number, matching the roadmap's `EX.Y` IDs when one exists). Pre-register Hypothesis, Splits, Baselines, and Success Criterion *before* running any code.

- **Roadmap phase**: [Phase X](../00-plan/roadmap.md#phase-x-...) · **Evaluation ladder rung**: Rung 1 / 2 / 3
- **Charter hypothesis**: [H1–H5](../00-plan/research-proposal.md#working-hypotheses-initial-portfolio)
- **Status**: planned | running | done | abandoned
- **Started / finished**: YYYY-MM-DD / YYYY-MM-DD

## Hypothesis

- **H**: <falsifiable statement>
- **Null**: <what you would observe if H is false>

## Why it moves the research forward

<What decision this result changes (model, data representation, baseline, verification harness, or next phase). State explicitly what you will do if H holds and what you will do if H fails.>

## Knowledge tested

- *Clinical / domain*: <clinical workflow, epidemiology, biostatistics, or health-system concept>
- *Technical*: <ML, calibration, causal inference, or evaluation concept>

## Design

- **Data**: <dataset, version, access tier, link to [datasets](../03-data/datasets.md); confirm zero PHI in repo>
- **Splits & leakage controls**: <patient-level grouping, hospital/site holdout, temporal cutoff, censoring handling>
- **Models and baselines**: <must include a strong simple baseline: prevalence/prior, logistic regression, GBDT, or unassisted prompt + clean negative controls>
- **Subgroup & failure slices**: <age/sex/site/prevalence/error-free controls where applicable>
- **Code / notebook**: <path or repo + commit>

## Metric and success criterion

- **Primary metric(s)**: <e.g., AUPRC, AUROC, Brier/ECE, strict pass@1, false-positive rate on clean controls, cost/latency>
- **Statistical test & threshold**: <confidence interval / permutation test / decision threshold chosen *before* running>

## Results

<Numbers, figures, seeds, compute/API cost, refusal counts. Note every deviation from the pre-registered design.>

## Learnings ledger

<2–4 crisp bullets to copy into [`LEARNINGS.md`](./LEARNINGS.md), tagged *new*, *confirms EX.Y*, or *contradicts EX.Y*.>

## Conclusion

- **Verdict**: H supported | H rejected | inconclusive
- **What I learned**:
- **Progress signal met?**: <yes/no, with a concrete reason>
- **Next step**: <the next experiment or roadmap update, also logged in [research-log](../research-log.md)>
