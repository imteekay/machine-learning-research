# Experiments

Index of experiments. Protocol template: [_template.md](./_template.md). Findings across experiments: [LEARNINGS.md](./LEARNINGS.md). Environment: numpy, scipy, scikit-learn, matplotlib only (the local PyTorch install is broken: `libtorch_cpu.dylib` missing), Python 3.9.

**All entries below are learning prototypes on synthetic data**: they test whether a mechanism behaves as the papers describe in a simulator whose ground truth is known. They are not evidence about real marketplaces. Each README was pre-registered before the run and records any post hoc change.

| ID | Question | Phase | Runtime | Verdict |
| --- | --- | --- | --- | --- |
| [E7.0](./E7.0-mini-recsys-poc.md) | Does a toy rebuild of the whole stack reproduce its design claims? | 7 (preview) | ~20–30 min | Search head beats GBDT, policy trade-off holds; geo, sequence, city-batch ablations did not help at toy scale |
| [E3.3](./E3.3-logq-two-tower/README.md) | Does logQ (global vs batch-conditional vs streaming) boost the tail under city-grouped batches? | 3 | 135 s | H1–H3 **rejected**: logQ restores the interaction distribution, it does not debias exposure |
| [E4.1](./E4.1-crosses-vs-gbdt/README.md) | Do explicit crosses (DCN V2, DLRM) beat an MLP and close the gap to GBDT? | 4 | 295 s | DCN ≈ MLP (+0.004 ± 0.005); tuned GBDT with gap features is the bar; bucket-embedding control confounded |
| [E8.2](./E8.2-diversity-rerankers/README.md) | Which re-ranker (MMR, DPP, calibrated, multiplier) wins on ground-truth slate utility? | 8 | 142 s | R1, R2, R5 pass; R3, R4, R6 fail. Overall not supported |
| [E9.1](./E9.1-interference-sim/README.md) | Which A/B design recovers the true global effect under shared, non-replenishing inventory? | 9 | 18 s | Customer-side biased under scarcity; listing-side strongly biased in demand regime; CUPED did not help; interleaving shows preference, not effect size |
| [E11.1](./E11.1-exploration-bandits/README.md) | Does exploration pay off for retiring, cold-start listings with delayed rewards? | 11 | 107 s | Thompson beats greedy and degrades less than UCB under delay; cold-start prior mattered most; replay error ~ sqrt(K) |

Run commands and versions are in each experiment's `CODE.md`.
