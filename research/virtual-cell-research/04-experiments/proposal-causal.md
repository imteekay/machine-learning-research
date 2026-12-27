# Experiments for the proposal: Learning cellular perturbation responses across contexts

Proposal: [causal-research-proposal.md](../00-plan/proposals/causal-research-proposal.md). **Question.** Does baseline cell state help predict how the response to an intervention differs in an unseen donor, beyond the average response?

Roles: **core** (tests the proposal's own question), **supporting** (evidence or method the proposal relies on), **prerequisite** (harness or baseline). One experiment can appear in several proposals; its single home is its domain folder.

| Role | Experiment | Domain | What it contributes | Status |
|---|---|---|---|---|
| core | [E4.7](./perturbation-and-causality/E4.7-mean-shift-split-ladder/) | perturbation-and-causality | Split-difficulty ladder against mean shift: how much gain survives harder splits. | done (H rejected) |
| core | [E4.4](./perturbation-and-causality/E4.4-target-or-shortcut/) | perturbation-and-causality | Target-or-shortcut: evaluation controls for perturbation prediction. | done (H supported, small effect) |
| supporting | [E4.6](./perturbation-and-causality/E4.6-delta-gap-norman/) | perturbation-and-causality | Delta gap on double perturbations. | done (H1 supported, H2 rejected) |
| supporting | [E4.8](./perturbation-and-causality/E4.8-zo1-retrieval-transport/) | perturbation-and-causality | Retrieval transport across cell lines versus the mean. | done (H1-H3 supported; transport only) |
| supporting | [E4.3](./perturbation-and-causality/E4.3-distributional-drug-response/) | perturbation-and-causality | Distributional drug response (responders versus non-responders), related to the sci-Plex experiment. | done |
| supporting | [E4.5](./perturbation-and-causality/E4.5-scgen-unseen-cell-type/) | perturbation-and-causality | Unseen cell-type response by latent arithmetic. | done |
| supporting | [E4.1 / E4.2](./perturbation-and-causality/E4.1-context-conditioned-perturbation/) | perturbation-and-causality | Does baseline context (RNA+ATAC) reduce out-of-distribution error? Result is a null, a calibration for the proposal. | done (H rejected; E4.2 exploratory) |
| supporting | [E4.9](./perturbation-and-causality/E4.9-causal-graph-edit-validation/) | perturbation-and-causality | Independent intervention evidence for graph repair. | done (H not supported; abstract simulated graphs) |
| supporting | [E1.3](./measurement-and-batch-effects/E1.3-donor-reidentification/) | measurement-and-batch-effects | Donor identifiability, relevant to unseen-donor splits. | done |
| prerequisite | [E0.4](./perturbation-and-causality/E0.4-minimal-virtual-cell/) | perturbation-and-causality | Minimal virtual cell on unseen knockouts: the baseline harness. | done |
| prerequisite | [E0.5](./perturbation-and-causality/E0.5-coexpression-vs-intervention/) | perturbation-and-causality | Co-expression versus intervention: why observational data cannot stand in for interventions. | done (H rejected) |
| prerequisite | [E0.2](./perturbation-and-causality/E0.2-tf-knockout-targets/) | perturbation-and-causality | Do knockouts move their known targets (QC for knockout data). | running |

## Not yet run for this proposal

- Proposal E0: synthetic control for context modulation versus batch shortcut (not started).
- Proposal E1: CD4+ T cells, unseen donor (primary test, not started).
- Proposal E2: sci-Plex, unseen compound (not started beyond E4.3).
- Proposal E3: Tahoe-100M, unseen cell line versus cancer type (not started).
- Proposal E4: colorectal organoids, transfer across patients (not started).
