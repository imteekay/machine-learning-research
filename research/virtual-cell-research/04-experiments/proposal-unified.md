# Experiments for the proposal: What must a cell model encode to understand biology, and does it transfer?

Proposal: [unified-masters-proposal.md](../00-plan/proposals/unified-masters-proposal.md). **Question.** Which encodings (causal structure, foundation-model pretraining, or both) make predictions transfer to new contexts, and how is that measured?

Roles: **core** (tests the proposal's own question), **supporting** (evidence or method the proposal relies on), **prerequisite** (harness or baseline). One experiment can appear in several proposals; its single home is its domain folder.

| Role | Experiment | Domain | What it contributes | Status |
|---|---|---|---|---|
| core | [E4.7](./perturbation-and-causality/E4.7-mean-shift-split-ladder/) | perturbation-and-causality | Transfer ladder against mean shift (proposal E1). | done (H rejected) |
| supporting | [E4.1 / E4.2](./perturbation-and-causality/E4.1-context-conditioned-perturbation/) | perturbation-and-causality | RNA+ATAC pilot, cited in the proposal as a null. | done (H rejected; E4.2 exploratory) |
| supporting | [E4.6](./perturbation-and-causality/E4.6-delta-gap-norman/) | perturbation-and-causality | Delta gap on Norman double perturbations. | done (H1 supported, H2 rejected) |
| supporting | [E4.4](./perturbation-and-causality/E4.4-target-or-shortcut/) | perturbation-and-causality | Shortcut controls for the transfer benchmark. | done (H supported, small effect) |
| supporting | [E2.1](./foundation-models/E2.1-mini-scgpt-vs-pca/) | foundation-models | Tiny foundation model versus PCA baseline (architecture families). | done (mini) |
| supporting | [E2.2](./foundation-models/E2.2-finetune-vs-lora/) | foundation-models | Fine-tuning versus simple baselines at different label budgets. | done (H rejected) |
| supporting | [E2.4](./foundation-models/E2.4-cross-species-transfer/) | foundation-models | Cross-species transfer with protein-language gene tokens. | done |
| supporting | [E2.6](./foundation-models/E2.6-gene-tokens-and-rank-truncation/) | foundation-models | Tokenization and rank truncation. | done (H supported) |
| supporting | [E2.3](./interpretability/E2.3-scfm-sae-pathways-vs-regulation/) | interpretability | What a foundation model encodes (pathways versus regulation). | done (H1 rejected, H2 supported) |
| supporting | [E2.3a](./interpretability/E2.3a-glyph-mini-sae-concept-discovery/) | interpretability | Interpretability pipeline on synthetic ground truth. | done |
| supporting | [E4.9](./perturbation-and-causality/E4.9-causal-graph-edit-validation/) | perturbation-and-causality | Causal-graph edit validation (proposal Q3: causal encoding). | done (H not supported; abstract simulated graphs) |
| supporting | [E1.1](./measurement-and-batch-effects/E1.1-integration-without-erasing-disease/) | measurement-and-batch-effects | Integration without erasing disease signal. | done (minimal) |
| supporting | [E1.3](./measurement-and-batch-effects/E1.3-donor-reidentification/) | measurement-and-batch-effects | Donor identifiability in the training data. | done |
| prerequisite | [E0.4](./perturbation-and-causality/E0.4-minimal-virtual-cell/) | perturbation-and-causality | Controlled-world harness on unseen knockouts (proposal E0 spirit). | done |

## Not yet run for this proposal

- Proposal E1: transfer-ladder benchmark on cancer data (L2) (not started).
- Proposal E2: specialist versus pooled training (not started).
- Proposal E3: does a causal encoding add transfer (not started).
- Proposal E4: donor and patient transfer (not started).
