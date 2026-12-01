# E6.7: Do virtual screens enrich for real hits once same-mechanism drugs are removed?

- **Roadmap phase**: [Phase 6](../../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) · Hypothesis ladder rung: 6
- **Status**: planned
- **Started / finished**: - / -
- **Driving paper**: [CellGemma](../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: on held-out Tahoe drugs, ranking drugs by predicted increase of a fixed target gene set (an antigen-presentation / MHC-I program, a proxy for the GPNMB screen) with a ridge or mean-shift predictor gives precision@20 of at least 2x random against measured upregulation, and still at least 1.5x random after removing every drug of the held-out mechanism class from training.
- **Null**: enrichment falls to 1.2x random or lower once same-mechanism drugs are removed, meaning the screen only rediscovers known mechanisms.

## Why it moves the research forward

The paper's wet-lab loop tests 5 compounds and has no random-compound arm, so it cannot say how much the model adds. Hit enrichment is the metric a screen is used for, and the metrics note lists it as untested. If H holds, simple predictors are a usable screening baseline for E6.3/E6.5; if it fails, closed-loop selection needs mechanism-aware features.

## Knowledge tested

- *Domain*: drug mechanism classes, antigen presentation programs, tumor-antigen modulation for cell therapy.
- *Technical*: precision@k and hit-rate-vs-k curves, enrichment over random with CIs, mechanism-grouped splits, selection and multiple-testing bias.

## Design

- **Data**: [Tahoe-100M](../../02-paper-notes/tahoe-100m.md) pseudobulk per drug and cell line; same subset as E4.7 where possible.
- **Splits**: hold out drugs by MoA class; compare with a split that removes only the query drug.
- **Models and baselines**: random ranking; per-cell-line mean; ridge on Morgan fingerprint + cell-line mean. A "hit" is a measured increase of the target program above a threshold set from the training distribution before any model is run.
- **Code / notebook**: to be added as a uv package like the other experiments.

## Metric and success criterion

Precision@20 and enrichment over random with bootstrap CI over drugs; full hit-rate-vs-k curve. Thresholds in H fixed before running; the hit definition is frozen in this file before the first model is scored.

## Results

(to be filled in after the run)

## Learnings ledger

(tag each *new*, *confirms E6.5* or *contradicts E6.5*)

## Conclusion

- **Verdict**: (H supported | H rejected | inconclusive)
- **What I learned**:
- **Progress signal met?**:
- **Next step**:
