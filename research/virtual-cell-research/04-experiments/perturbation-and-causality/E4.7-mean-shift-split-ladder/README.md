# E4.7: Does the gain over mean-shift shrink along the split-difficulty ladder, even for a linear model?

- **Roadmap phase**: [Phase 4](../../../00-plan/roadmap.md#phase-4-perturbation-modeling-and-causal-prediction) · Hypothesis ladder rung: 4
- **Status**: done (H rejected)
- **Started / finished**: 2026-12-01 / 2026-12-01
- **Code package**: `meanshift_ladder` ([CODE.md](./CODE.md))
- **Driving paper**: [CellGemma](../../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: on Tahoe-100M pseudobulk, a ridge model (Morgan fingerprint + cell-line mean) has a Pearson-delta gain over the mean-shift baseline that decreases monotonically across unseen drug-cell pair, unseen drug, unseen mechanism, unseen cell line, matching the ordering CellGemma reports. Under Systema correction the unseen-cell-line gain has a 95% CI that includes zero.
- **Null**: the gain does not decrease monotonically (ordering not reproduced), or the unseen-cell-line gain stays clearly above zero after correction.

## Why it moves the research forward

CellGemma reports gains of +0.02 to +0.31 over mean-shift with no CI and no linear baseline that receives the same priors. If H holds, the right bar for any LLM is the ridge model with the same priors, and the LLM's extra value must be shown above it; if the null holds, non-linear structure exists that is worth an MLP or LLM. Either way the ladder table becomes the standard evaluation for Phase 4.

## Knowledge tested

- *Domain*: drug mechanism-of-action classes and cell-line sensitivity; systematic (shared) response vs specific response.
- *Technical*: pseudobulk differential expression, Pearson on delta over top-DE genes, [Systema](../../../02-paper-notes/systema.md) correction, MoA-grouped splits, perturbation-level bootstrap.

## Design

- **Data**: [Tahoe-100M](../../../02-paper-notes/tahoe-100m.md), streamed from Hugging Face (first use of Tahoe in this repo). **Deviations from the plan**: every 8th parquet shard (424 of 3,388, about 12.5% of cells), only the 5 uM samples and the DMSO controls (so one dose, not all three), a 3,000-gene panel (the most detected genes in shard 0), mean of per-cell log1p(CPM 1e4) per (sample, cell line), units with at least 30 cells. Result: 16,591 (drug, cell line) rows, 378 drugs, 48 cell lines with a DMSO control, median 205 cells per row. Controls: per-cell-line DMSO mean.
- **Splits**: four rungs defined by what is withheld: pair, drug, MoA class, cell line. Withhold a whole MoA class, not one drug, to avoid analogue leakage.
- **Models and baselines**: control (no change); mean-shift with the prior that fits the rung (per-drug mean for pair, per-cell-line mean for drug/MoA, global mean for cell line); ridge on fingerprint + cell-line mean. Optional extension, only if a GPU is free: `google/cellgemma-e4b` zero-shot on the same held-out drugs (clearly flagged as extension; overlap with its training data must be checked first since Tahoe is in its training mix).
- **Ridge details**: features = Morgan fingerprint (2048 bits, radius 2) reduced by SVD to 64 dims, the cell line control profile reduced by PCA to 16 dims, and a 32x8 interaction block; target = residual over the rung prior (leave-one-out for training rows); alpha from {1 ... 1e5} chosen on a group-held-out validation split inside training (pair: random rows; drug/MoA: drugs; cell: lines). `ridge_direct` (no prior) is reported as a control. Three random splits per rung (20% held out; MoA rung withholds whole named classes of `moa-fine`, never "unclear").
- **Priors**: pair and cell-line rungs (drug seen): mean delta of that drug over training lines. Drug and MoA rungs (drug unseen): mean delta of that cell line over training drugs.
- **Metric detail (deviation)**: the primary Pearson is over the 50 genes with the highest variance of delta across training rows (fixed before scoring), computed per row, averaged per drug, bootstrapped over drugs (1,000 draws). Also reported: all 3,000 genes, MSE, and a Systema-style version (subtract the training mean delta of the same cell line, or the global mean for unseen lines, from prediction and truth; my own implementation, not the Systema code). No replicate noise ceiling. The optional zero-shot CellGemma extension was **not run** (no GPU here).
- **Code / notebook**: [CODE.md](./CODE.md).

## Metric and success criterion

Pearson on delta over the top 50 DE genes (fixed from training data), 95% bootstrap CI over drugs; Systema-corrected version reported alongside. H holds if the four mean gains are ordered pair > drug > MoA > cell line with the first and last differing outside the CI, and the corrected cell-line CI contains zero. Thresholds fixed before running.

## Results

Primary metric, Pearson delta over the 50 training-variance genes, mean over drugs with 95% bootstrap CI over drugs (3 splits each). Gain = ridge on residual minus mean-shift prior.

| Rung | control | mean-shift prior | ridge on residual | gain over prior (95% CI) | ridge without prior (gain) |
|---|---|---|---|---|---|
| Unseen pair | 0 | 0.832 (0.826 to 0.838) | 0.847 (0.842 to 0.853) | +0.015 (+0.014 to +0.017) | 0.520 (-0.312) |
| Unseen drug | 0 | 0.435 (0.407 to 0.461) | 0.420 (0.389 to 0.448) | -0.015 (-0.033 to +0.003) | 0.396 (-0.039) |
| Unseen MoA | 0 | 0.406 (0.373 to 0.441) | 0.406 (0.374 to 0.439) | -0.000 (-0.011 to +0.009) | 0.368 (-0.039) |
| Unseen cell line | 0 | 0.832 (0.825 to 0.838) | 0.837 (0.831 to 0.843) | +0.005 (+0.005 to +0.006) | 0.504 (-0.327) |

- **Pre-registered rules**: order pair > drug > MoA > cell line: **not met** (+0.015, -0.015, -0.000, +0.005). Pair minus cell-line gain: +0.010 (+0.008 to +0.011), outside the CI, so that part holds. Systema-style unseen-cell-line gain: +0.0075 (+0.0066 to +0.0083), **CI excludes zero** (tiny but precise, 378 drugs). H needs all three: **rejected**.
- All 3,000 genes give the same picture (gains +0.017, -0.016, -0.001, +0.003). MSE on the top genes: ridge improves on the prior by 0.003 (pair) and 0.001 (cell line), no change for unseen drugs.
- **Systema-style, unseen drug and MoA rungs**: the prior is the cell-line mean, which is also the correction centre, so the corrected prior is exactly zero by construction (Pearson 0.000). The ridge residual correlates with the true residual at 0.076 (0.035 to 0.115) for unseen drugs and 0.073 (0.029 to 0.114) for unseen MoA; fingerprint features do carry a small amount of drug-specific signal. For pair and cell-line rungs the corrected prior stays high (0.781, 0.792) because it keeps the drug-specific mean.
- The ridge alpha was at 1e4 to 1e5 and a grid up to 1e8 (`--wide`, `results/e47_wide.json`) gave identical numbers.
- The difficulty axis in this data is whether the drug was seen: prior Pearson 0.832 (pair), 0.832 (cell line) vs 0.435 (drug), 0.406 (MoA).
- **Pre-registration flaw**: the H said the ordering matches CellGemma's. It does not: the model card's Tahoe gaps over mean-shift are pair +0.20, unseen drug +0.30, unseen MoA +0.26, unseen cell line +0.14, so the paper's own ordering is not monotone either. I had not checked the card's Tahoe rows before writing the H. The gains here are not comparable in size to the paper's (their metric is on DEGs, ours is on 50 high-variance genes of a 3,000-gene panel).

## Learnings ledger

- *Biology*: Tahoe drug effects are shared across cell lines. The mean delta of a drug over other lines predicts a held-out line at Pearson 0.83 on the 50 most variable genes; for an unseen drug the cell-line mean predicts 0.41 to 0.44. (*new*)
- *ML*: a ridge on fingerprint and cell-line embeddings adds at most +0.015 over the right prior (pair), +0.005 (unseen line), and nothing for unseen drugs or MoA (-0.015 and -0.000, CIs include 0); fitted without the prior it is far worse when the drug is seen (-0.31 to -0.33). Always fit the residual. (*new*)
- *ML*: with a Systema-style correction the corrected prior is zero when the prior equals the correction centre (unseen drug, MoA), so use another reference there; the ridge residual then correlates 0.07 to 0.08 with the true residual. (*new*)
- *ML*: a tiny effect can still exclude zero with 378 drugs (+0.0075 Systema-style, unseen line); decision rules need an effect-size floor, not only "CI includes zero". (*new*)
- *Process*: check the source's numbers before pre-registering a direction; the paper's Tahoe gaps (+0.20, +0.30, +0.26, +0.14) are not monotone. (*contradicts the E4.7 H premise*)

## Conclusion

- **Verdict**: H rejected (ordering not monotone; Systema-style unseen-cell-line gain +0.0075 with a CI that excludes zero, though negligible in size).
- **What I learned**: on Tahoe the per-drug mean over other cell lines already explains most of the held-out response, and a linear fingerprint model adds at most 0.015 Pearson; difficulty is driven by whether the drug was seen. So the mean-shift prior is the bar, and in this data a linear model with the same priors does not close any of the gap the paper reports, which leaves open whether a non-linear model or an LLM does.
- **Caveats**: 12.5% of shards, one dose (5 uM), 3,000-gene panel, pseudobulk of about 200 cells per row, no replicate ceiling, my own Systema-style correction, primary metric on 50 high-variance genes (not DEGs), a linear model only (no MLP, GEARS or CellGemma). The zero-shot CellGemma extension was not run.
- **Progress signal met?**: yes: a four-rung table with CIs and Systema-style values on the largest chemical perturbation data in the repo.
- **Next step**: add an MLP or CellGemma-style comparison on the same splits and a DEG-based metric; E6.7 reuses these pseudobulk rows. Logged in [research-log](../../../research-log.md).
