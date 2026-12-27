# Perturbation and causality

**Domain question.** Can models predict responses to unseen knockouts, drugs and contexts better than a mean-shift baseline, and are they learning the target or a shortcut?

**Used by proposals:** causal, unified, multiomics. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Gene regulation and perturbation; Pharmacology and dose-response; Perturbation priors and split ladders; Retrieval transport; Graph-edit selection).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E0.2](./E0.2-tf-knockout-targets/) | Do knockouts move their known targets? | running | `perturbseq_mini` |
| [E0.4](./E0.4-minimal-virtual-cell/) | Can a minimal virtual cell predict unseen knockouts? | done | `vcell` |
| [E0.5](./E0.5-coexpression-vs-intervention/) | Does observational co-expression predict knockout effects? | done (H rejected) | `coexp_mini` |
| [E4.1 / E4.2](./E4.1-context-conditioned-perturbation/) | Does ATAC context reduce OOD error for unseen knockouts and contexts, and where? | done (H rejected; E4.2 exploratory) | `ctxpert_mini` |
| [E4.3](./E4.3-distributional-drug-response/) | Do distributional models capture responders vs non-responders to drugs? | done | `flowpert_mini` |
| [E4.4](./E4.4-target-or-shortcut/) | Are we learning the target or the shortcut? | done (H supported, small effect) | `shortcut_mini` |
| [E4.5](./E4.5-scgen-unseen-cell-type/) | Does latent arithmetic predict an unseen cell type's response? | done | `scgen_mini` |
| [E4.6](./E4.6-delta-gap-norman/) | Does the delta gap hold on Norman double perturbations? | done (H1 supported, H2 rejected) | `deltagap_mini` |
| [E4.7](./E4.7-mean-shift-split-ladder/) | Does the gain over mean-shift shrink along the split ladder, even for a linear model? | done (H rejected) | `meanshift_ladder` |
| [E4.8](./E4.8-zo1-retrieval-transport/) | Does retrieval transport across four Replogle-Nadig lines beat the mean, and does prediction size flag when to trust it? | done (H1-H3 supported; transport only) | `zo1_mini` |
| [E4.9](./E4.9-causal-graph-edit-validation/) | Does intervention-based graph-edit ranking beat observational fit on unseen intervention targets? | done (H not supported; abstract simulated graphs) | `benchmark.py` |

Placement notes: E4.1 sits here because its question is out-of-distribution perturbation error (it uses ATAC, so it is also cited from multiomics-chromatin); E0.5 compares observational co-expression with interventional effects.
