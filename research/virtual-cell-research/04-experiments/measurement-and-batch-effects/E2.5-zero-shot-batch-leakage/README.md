# E2.5: Do zero-shot scFM embeddings leave the technical batch behind?

- **Roadmap phase**: [Phase 2](../../../00-plan/roadmap.md#phase-2-single-cell-foundation-models) · Hypothesis ladder rung: 2
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Driving paper notes**: [Harmonised benchmarking](../../../02-paper-notes/harmonised-benchmarking-fms-sc-spatial.md), [unified framework benchmark](../../../02-paper-notes/unified-framework-benchmark-scfms.md), [zero-shot limitations](../../../02-paper-notes/zero-shot-scfm-limitations.md), [Geneformer](../../../02-paper-notes/geneformer.md)

## Hypothesis

- **H**: frozen Geneformer V1-10M embeddings (rank encoding, claimed to be robust to technical effects) carry less within-cell-type assay structure *per unit of cell-type signal* than HVG-PCA-50 (leakage / purity lower by ≥ 10% relative). *Null*: equal or higher.

## Why it moves the research forward

E2.2 showed frozen Geneformer annotates worse than PCA. The benchmark papers say scFM embeddings are not better than PCA zero-shot. The remaining claim in favour of rank-value models is robustness to batch. If it fails, scFM embeddings cannot be assumed to remove donor or platform effects, which matters for every later cross-cohort claim (E1.1, E6.1).

## Knowledge tested

- *Domain*: 10x 3' vs 5' chemistry and platform versions as technical covariates; depth and detected-gene count as nuisance factors.
- *Technical*: rank-value encoding, mean-pooled hidden states, kNN purity, within-type batch mixing, random-init control, bootstrap CIs.

## Design

- **Data**: the E2.2 test pool (6,000 human PBMC-type cells from CELLxGENE Census, 7 coarse cell types, 10 assay labels, 447 donors; see E1.2/E2.2). Counts come from the E1.2 pool.
- **Embeddings**: HVG(2,000) + scale + PCA-50 (unsupervised, fit on the same cells); Geneformer V1-10M frozen, mean-pooled; Geneformer random-init (negative control).
- **Metrics**: cell-type kNN purity (k = 15, macro over types); within-type assay leakage = same-assay neighbour fraction among same-type neighbours minus the expected random fraction (0 = mixed); shuffled-assay control; leakage per purity; 5-fold ridge R² for log total counts.
- **Seeds / uncertainty**: bootstrap over cells (30 resamples, duplicates removed), 95% CI.
- **Pre-registration**: a 1,500-cell `--quick` pilot ran first (it gave the opposite sign for purity, which is why the full 6,000 cells are the confirmatory run). Success criterion fixed before the confirmatory run.

## Metric and success criterion

H holds if (leakage / purity)(Geneformer frozen) ≤ 0.9 × (leakage / purity)(PCA) and the bootstrap CI of the leakage difference is below 0.

## Results

| Embedding | Purity | Assay leakage | Leakage / purity | Depth R² |
|---|---|---|---|---|
| PCA-50 | 0.690 [0.653, 0.680]* | 0.553 [0.498, 0.521]* | 0.800 | 0.83 |
| Geneformer frozen | 0.649 [0.624, 0.649] | 0.502 [0.442, 0.477]* | 0.773 | 0.97 |
| Geneformer random-init | 0.431 | 0.280 | 0.648 | 0.55 |

*Bootstrap intervals use de-duplicated resamples and sit below the point estimate; read them as a width, not as a coverage statement. Shuffled-assay leakage ≈ 0 for all (−0.003 to 0.007).

- Difference (frozen − PCA): leakage −0.068 to −0.027, purity −0.039 to −0.019 (bootstrap CI).
- Leakage / purity: 0.773 vs 0.800, a 3% relative reduction, far from the 10% target.

## Conclusion

- **Verdict**: H rejected (Null holds). Geneformer frozen has less leakage than PCA, but also less cell-type signal, and the ratio is nearly the same.
- **What I learned**: (1) Assay structure survives inside a cell type for every embedding (leakage 0.28 to 0.55 above chance), including a *random-init* network (0.28): rank encoding does not remove it. (2) The trained model is *more* depth-sensitive than PCA (R² 0.97 vs 0.83 for log total counts), consistent with rank length and detected-gene count leaking in. (3) Less leakage is not "better" unless purity is held: random-init has the lowest leakage per purity only because it carries almost no signal. (4) The 1,500-cell pilot flipped the purity ordering, so small kNN benchmarks are unstable.
- **Caveats**: assay is confounded with donor and dataset in Census; 6,000 cells, one tissue; Geneformer V1-10M only; no scVI or Harmony-corrected PCA control; k fixed at 15.
- **Progress signal**: a two-number readout (purity, leakage per purity) with random-init and shuffled controls for any embedding.
- **Next step**: add a batch-corrected PCA reference and a larger model (scGPT, TranscriptFormer) if weights are available.

## Learnings ledger

- Frozen Geneformer V1-10M has 3% less within-type assay leakage per unit of purity than PCA-50 (0.773 vs 0.800), i.e. no real batch robustness; it also encodes sequencing depth more (R² 0.97 vs 0.83). (E2.5, *new*; consistent with E2.2)
- A random-init transformer still carries assay structure (0.28), so leakage must be reported per unit of biological signal, never alone. (E2.5, *confirms E2.1*)
- kNN purity orderings can flip between 1,500 and 6,000 cells; pilots are not evidence. (E2.5, *new*)
