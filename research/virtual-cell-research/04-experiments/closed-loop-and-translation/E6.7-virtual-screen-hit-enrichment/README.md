# E6.7: Do virtual screens enrich for real hits once same-mechanism drugs are removed?

- **Roadmap phase**: [Phase 6](../../../00-plan/roadmap.md#phase-6-world-models-closed-loop-and-clinical-translation) · Hypothesis ladder rung: 6
- **Status**: done (H rejected)
- **Started / finished**: 2026-12-01 / 2026-12-01
- **Code package**: `hit_enrichment` ([CODE.md](./CODE.md))
- **Driving paper**: [CellGemma](../../../02-paper-notes/cellgemma.md)

## Hypothesis

- **H**: on held-out Tahoe drugs, ranking drugs by predicted increase of a fixed target gene set (an antigen-presentation / MHC-I program, a proxy for the GPNMB screen) with a ridge or mean-shift predictor gives precision@20 of at least 2x random against measured upregulation, and still at least 1.5x random after removing every drug of the held-out mechanism class from training.
- **Null**: enrichment falls to 1.2x random or lower once same-mechanism drugs are removed, meaning the screen only rediscovers known mechanisms.

## Why it moves the research forward

The paper's wet-lab loop tests 5 compounds and has no random-compound arm, so it cannot say how much the model adds. Hit enrichment is the metric a screen is used for, and the metrics note lists it as untested. If H holds, simple predictors are a usable screening baseline for E6.3/E6.5; if it fails, closed-loop selection needs mechanism-aware features.

## Knowledge tested

- *Domain*: drug mechanism classes, antigen presentation programs, tumor-antigen modulation for cell therapy.
- *Technical*: precision@k and hit-rate-vs-k curves, enrichment over random with CIs, mechanism-grouped splits, selection and multiple-testing bias.

## Design

- **Data**: the E4.7 Tahoe-100M pseudobulk rows ([E4.7 data](../../perturbation-and-causality/E4.7-mean-shift-split-ladder/CODE.md): 16,591 drug x cell-line rows, 378 drugs at 5 uM, 48 lines, 3,000-gene panel). Run E4.7's `build_data.py` first.
- **Frozen before any model was scored** (2026-12-01):
  - *Target program* (MHC-I antigen presentation, proxy for the GPNMB screen logic): the 9 genes of the classical presentation and peptide-loading machinery that are in the panel: HLA-A, HLA-B, HLA-C, HLA-E, B2M, TAPBP, CALR, PDIA3, CANX. TAP1, TAP2, PSMB8, PSMB9, NLRC5 are not in the 3,000-gene panel (checked for presence only, no effects looked at). Score of a row = mean delta (log1p CPM-1e4, drug minus DMSO) over these 9 genes.
  - *Hit*: a (drug, cell line) row whose measured score is at least max(q90 of the training rows' scores, 0).
  - *Screen*: one screen per cell line; rank the held-out drugs by predicted score, take the top 20; precision@20 = hits / 20; the base rate is the hit fraction among that line's held-out drugs; enrichment = mean precision@20 / mean base rate over lines (bootstrap over lines, 1,000 draws), 3 splits.
  - *Two regimes*: "drug split" (random 20% of drugs held out; analogues may remain in training) and "MoA split" (whole named `moa-fine` classes held out and removed from training).
- **Splits**: as in E4.7 (`make_split` with the same seeds).
- **Models and baselines**: random ranking (permutation mean); per-cell-line mean prior (a constant per line, so ties broken at random, expected enrichment 1 by construction); ridge on the residual over that prior (E4.7 model); extras beyond the plan: ridge without the prior, and a Tanimoto 5-nearest-training-drugs predictor (mean of their program score, line-agnostic) as an explicit "same chemistry" baseline.
- **Code / notebook**: [CODE.md](./CODE.md).

## Metric and success criterion

Precision@20 and enrichment over random with bootstrap CI over drugs; full hit-rate-vs-k curve. Thresholds in H fixed before running; the hit definition is frozen in this file before the first model is scored.

## Results

Top-20 screens per cell line on held-out drugs (136 screens in the drug split, 135 in the MoA split: 3 splits x lines with at least 20 held-out drugs). Enrichment = mean precision@20 / mean base rate, 95% bootstrap CI over screens. The hit threshold (q90 of training-row scores) was 0.059 to 0.072; the base rate of hits among held-out drugs was 0.104 (drug split) and 0.148 (MoA split).

| Predictor | Drug split: enrichment (95% CI), precision | MoA split: enrichment (95% CI), precision |
|---|---|---|
| Random ranking | 0.99 (0.90 to 1.09), 0.104 | 0.97 (0.90 to 1.05), 0.144 |
| Per-cell-line mean prior (ties) | 1.00 (0.91 to 1.09), 0.105 | 1.02 (0.95 to 1.10), 0.150 |
| **Ridge on residual (the H predictor)** | **0.95 (0.86 to 1.04), 0.100** | **0.86 (0.78 to 0.94), 0.127** |
| Ridge without prior | 0.96 (0.88 to 1.05), 0.100 | 0.79 (0.71 to 0.86), 0.116 |
| Tanimoto 5-NN (extra) | 1.33 (1.25 to 1.41), 0.139 | 1.52 (1.44 to 1.61), 0.225 |
| Oracle: the drug's own measured score in the other lines (ceiling, not a valid predictor) | 3.21 (3.08 to 3.32), 0.335 | 3.01 (2.90 to 3.11), 0.444 |

- **Pre-registered rules**: ridge enrichment >= 2x in the drug split: **not met** (0.95). >= 1.5x in the MoA split: **not met** (0.86). The null (<= 1.2x under MoA removal) is **met**. H rejected.
- The ridge model is at or below random in both regimes (0.86 in the MoA split is below 1 with a CI that excludes 1: the fingerprint model mildly anti-ranks).
- Tanimoto nearest neighbours reach 1.33x and 1.52x, a modest signal from chemical similarity, higher in the MoA split than in the drug split (not expected; one explanation is the larger base rate and 135 screens drawn from 3 splits, one of which has a 0.19 hit rate).
- The oracle ceiling (3.0 to 3.2x) shows the program score is a repeatable property of a drug across lines and the hits are not pure measurement noise; the gap between 1x and 3x is what a screening model would need to close.
- The two random ranking runs of the same script gave 1.07 and 0.92 for the drug and MoA splits before an unrelated change shifted the random stream (final: 0.99 and 0.97), so enrichments within about 0.1 of 1 are not distinguishable from random; the bootstrap over lines does not capture this ranking noise or the split-to-split variation (3 splits).
- Hit-rate-vs-k curves: `results/e67_hit_rate_curves.png`; raw numbers: `results/e67.json`, `results/screens.parquet`, `results/curves.parquet`.

## Learnings ledger

- *Biology*: whether a drug raises the MHC-I program (HLA-A/B/C/E, B2M, TAPBP, CALR, PDIA3, CANX) is a stable property of the drug across cell lines (oracle 3.0 to 3.2x), but it is not predicted by Morgan-fingerprint ridge models; nearest chemical neighbours help a little (1.3 to 1.5x). (*new*)
- *ML*: a model that gains 0.015 Pearson over the prior (E4.7) can have no screening value at all: enrichment at top-20 was 0.95x and 0.86x. Correlation-style metrics do not forecast hit enrichment. (*new*, *extends E4.7*)
- *ML*: the per-cell-line mean prior has no ranking information across drugs (ties), so for unseen drugs the whole screen rests on the learned residual. (*new*)
- *ML*: report a random-ranking arm and an oracle ceiling next to any enrichment; random runs moved by 0.1 between code revisions. (*new*)
- *Biology / process*: the panel lacks TAP1, TAP2, PSMB8, PSMB9 and NLRC5, so the antigen-presentation proxy is the classical loading-complex genes only. (*limitation*)

## Conclusion

- **Verdict**: H rejected; the null is met (ridge enrichment 0.86x under MoA removal, 0.95x in the drug split).
- **What I learned**: with a fingerprint ridge, a virtual screen for MHC-I program induction on held-out Tahoe drugs is no better than random, even without removing same-mechanism drugs; a chemical-similarity baseline gets 1.3 to 1.5x; the signal exists across cell lines (3x oracle). So "the model beats the mean" (E4.7) and "the model finds hits" are different claims; the second needs its own test with a random arm. CellGemma's 3 of 5 wet-lab hits has no such arm, so it cannot be compared with these numbers.
- **Caveats**: a linear fingerprint model only (not CellGemma, an MLP or GEARS); 9-gene program from a 3,000-gene panel; threshold at the training q90 (a different hit definition would change the base rate); pseudobulk of about 200 cells per row; 5 uM only; the "hit" is a transcript change, not surface protein; 3 splits and bootstrap over lines, with no replicate noise ceiling; Tahoe is cancer cell lines in vitro; the oracle is a diagnostic, not a predictor.
- **Progress signal met?**: yes: an enrichment table with a random arm, a same-chemistry baseline and an oracle ceiling that any future model can be dropped into.
- **Next step**: run the same screens with an MLP, a GEARS-style or CellGemma predictor and a DEG-based hit definition; add dose and the missing antigen-presentation genes. Logged in [research-log](../../../research-log.md).
