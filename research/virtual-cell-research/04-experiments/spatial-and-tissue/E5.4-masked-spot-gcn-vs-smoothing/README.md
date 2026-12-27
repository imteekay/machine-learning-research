# E5.4: Does a masked-spot GCN beat spatial smoothing on Visium?

- **Roadmap phase**: [Phase 5](../../../00-plan/roadmap.md#phase-5-spatial-and-tissue-level-modeling) · Hypothesis ladder rung: 5
- **Status**: done
- **Started / finished**: 2026-11-30 / 2026-11-30
- **Driving paper notes**: [SAGE-FM](../../../02-paper-notes/sage-fm.md), [SPATIA](../../../02-paper-notes/spatia.md), [harmonised benchmarking](../../../02-paper-notes/harmonised-benchmarking-fms-sc-spatial.md)

## Hypothesis

- **H**: a small GCN trained with SAGE-FM's objective (predict a masked spot's expression from its neighbours' expression) predicts held-out spots' expression better than the best non-learned spatial baseline (neighbour mean or Gaussian kernel smoothing), by ≥ 0.02 median gene-wise Pearson on both random and contiguous-block holdouts. *Null*: no gain over smoothing.

## Why it moves the research forward

Spatial foundation models (SAGE-FM, SPATIA, SToFM) claim to learn tissue structure, yet SAGE-FM has no smoothing baseline. E5.3 found a learned niche encoder never beat hand-crafted neighbour smoothing for niche clustering. This tests the same question on a different task (expression imputation) and technology (Visium), and gives a floor for the Phase 5 claim "spatial context adds information a model must learn".

## Knowledge tested

- *Domain*: Visium spots (55 µm, several cells each), spatial autocorrelation of expression, anatomical boundaries in mouse brain.
- *Technical*: graph message passing, masked-node self-supervision, random vs contiguous-block holdout, graph-shuffle negative control, gene-wise paired bootstrap.

## Design

- **Data**: 10x Genomics V1 Mouse Brain Sagittal Posterior (3,355 in-tissue spots), top-2,000 variance genes of log1p(1e4-normalised) counts. Coordinates are in units of spot spacing.
- **Methods**: global mean (constant, gene-wise Pearson is 0 by construction); inverse-distance mean of the 6 nearest training spots; Gaussian kernel smoothing (bandwidth from {1, 1.5, 2.5, 4} spacings chosen on a 15% validation subset of the training spots); GCN (linear encoder, two mean-aggregation layers, linear decoder, 128 hidden, 150 epochs, 20% centre masking); the same GCN trained and tested on a random graph (negative control).
- **Splits**: 20% held-out spots, 5 repetitions each of (a) random spots, (b) the 20% of spots nearest a random centre (a contiguous block). Held-out spots are inserted as masked nodes linked to their 6 nearest training spots.
- **Pre-registration**: design fixed after a 2-repetition `--quick` pilot (1,000 genes, 60 epochs), in which the GCN lost clearly to smoothing. Epochs were raised to 150 before the confirmatory run; nothing else was tuned on test spots.

## Metric and success criterion

Median over genes of the Pearson correlation between predicted and observed expression across held-out spots. Paired bootstrap over genes (1,000) for mean differences. H holds if the CI of GCN − best smoothing baseline has a lower bound ≥ 0 and the mean ≥ 0.02 on both splits.

## Results

Mean over 5 repetitions of the median gene-wise Pearson:

| Method | Random spots | Contiguous block |
|---|---|---|
| global mean | 0 (constant) | 0 (constant) |
| neighbour mean | 0.349 | 0.101 |
| kernel smoothing | 0.389 | 0.066 |
| GCN | 0.365 | 0.102 |
| GCN, shuffled graph | −0.003 | 0.002 |

Paired gene-level differences (GCN − other), mean [95% CI]:

| Contrast | Random | Block |
|---|---|---|
| vs neighbour mean | +0.003 [−0.001, 0.007] | −0.012 [−0.015, −0.010] |
| vs kernel smoothing | −0.030 [−0.034, −0.027] | +0.024 [0.021, 0.027] |
| vs shuffled graph | +0.385 [0.378, 0.391] | +0.107 [0.104, 0.110] |

The block-split standard deviation across repetitions is 0.09 (the block position matters).

## Conclusion

- **Verdict**: H rejected. The GCN matches the neighbour mean (random: +0.003, CI includes 0; block: −0.012) and loses to tuned kernel smoothing on random holdouts (−0.030). It only beats kernel smoothing on blocks, where the bandwidth tuned on random validation spots is too narrow.
- **What I learned**: (1) the graph carries all the signal: with a shuffled graph the GCN is at 0, so the learned model is a smoother. (2) A simple tuned smoother is as good as the learned message-passing model for expression imputation, as E5.3 found for niche clustering. (3) Contiguous holdouts are much harder than random ones (0.10 vs 0.35–0.39): random-spot masking, as in SAGE-FM's masked-central-spot objective, mostly measures local smoothness. (4) The baseline's tuning protocol decides the winner on the block split.
- **Caveats**: one Visium section; per-spot expression of 2,000 HVGs; a small GCN with a fixed budget (no tuning of depth, width or epochs beyond the pilot); no spot-level cell-type labels; SAGE-FM itself was not run.
- **Progress signal**: a spatial baseline table (neighbour mean, tuned kernel, shuffled graph, random and block holdouts) any spatial model must beat.
- **Next step**: add a deconvolution or cell-type-aware target and a second section for cross-section transfer, where smoothing cannot be used.

## Learnings ledger

- A masked-spot GCN (SAGE-FM objective) equals neighbour-mean smoothing on random Visium holdouts (+0.003, CI [−0.001, 0.007]) and loses to tuned Gaussian smoothing by 0.030; its whole gain over a shuffled-graph control (+0.385) is the graph. (E5.4, *confirms E5.3*)
- Contiguous-block holdouts drop held-out gene-wise Pearson from 0.35–0.39 to 0.07–0.10; random-spot masking mostly measures local smoothness. (E5.4, *new*)
