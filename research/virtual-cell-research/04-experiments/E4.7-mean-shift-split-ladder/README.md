# E4.7: Does the gain over mean-shift shrink along the split-difficulty ladder, even for a linear model?

- **Roadmap phase**: [Phase 4](../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4
- **Status**: planned
- **Started / finished**: - / -
- **Driving paper**: [CellGemma](../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: on Tahoe-100M pseudobulk, a ridge model (Morgan fingerprint + cell-line mean) has a Pearson-delta gain over the mean-shift baseline that decreases monotonically across unseen drug-cell pair, unseen drug, unseen mechanism, unseen cell line, matching the ordering CellGemma reports. Under Systema correction the unseen-cell-line gain has a 95% CI that includes zero.
- **Null**: the gain does not decrease monotonically (ordering not reproduced), or the unseen-cell-line gain stays clearly above zero after correction.

## Why it moves the research forward

CellGemma reports gains of +0.02 to +0.31 over mean-shift with no CI and no linear baseline that receives the same priors. If H holds, the right bar for any LLM is the ridge model with the same priors, and the LLM's extra value must be shown above it; if the null holds, non-linear structure exists that is worth an MLP or LLM. Either way the ladder table becomes the standard evaluation for Phase 4.

## Knowledge tested

- *Domain*: drug mechanism-of-action classes and cell-line sensitivity; systematic (shared) response vs specific response.
- *Technical*: pseudobulk differential expression, Pearson on delta over top-DE genes, [Systema](../../02-paper-notes/systema.md) correction, MoA-grouped splits, perturbation-level bootstrap.

## Design

- **Data**: [Tahoe-100M](../../02-paper-notes/tahoe-100m.md) subset (about 100M cells total; a pseudobulk per drug, concentration and cell line of a fixed subset of cell lines and drugs that fits the machine; first use of Tahoe in this repo).
- **Splits**: four rungs defined by what is withheld: pair, drug, MoA class, cell line. Withhold a whole MoA class, not one drug, to avoid analogue leakage.
- **Models and baselines**: control (no change); mean-shift with the prior that fits the rung (per-drug mean for pair, per-cell-line mean for drug/MoA, global mean for cell line); ridge on fingerprint + cell-line mean. Optional extension, only if a GPU is free: `google/cellgemma-e4b` zero-shot on the same held-out drugs (clearly flagged as extension; overlap with its training data must be checked first since Tahoe is in its training mix).
- **Code / notebook**: to be added as a uv package like the other experiments.

## Metric and success criterion

Pearson on delta over the top 50 DE genes (fixed from training data), 95% bootstrap CI over drugs; Systema-corrected version reported alongside. H holds if the four mean gains are ordered pair > drug > MoA > cell line with the first and last differing outside the CI, and the corrected cell-line CI contains zero. Thresholds fixed before running.

## Results

(to be filled in after the run)

## Learnings ledger

(tag each *new*, *confirms E4.6* or *contradicts E4.6*)

## Conclusion

- **Verdict**: (H supported | H rejected | inconclusive)
- **What I learned**:
- **Progress signal met?**:
- **Next step**:
