# Experiments for the proposal: Multiomics virtual cell

Proposal: [research-proposal.md](../00-plan/proposals/research-proposal.md). **Question.** Does epigenetic context (scATAC) reduce out-of-distribution error in predicting single-gene knockout responses?

Roles: **core** (tests the proposal's own question), **supporting** (evidence or method the proposal relies on), **prerequisite** (harness or baseline). One experiment can appear in several proposals; its single home is its domain folder.

| Role | Experiment | Domain | What it contributes | Status |
|---|---|---|---|---|
| core | [E3.1](./multiomics-chromatin/E3.1-atac-regulatory-info/) | multiomics-chromatin | Is ATAC information regulatory (versus technical)? | done |
| core | [E3.2](./multiomics-chromatin/E3.2-rna-atac-alignment/) | multiomics-chromatin | Can paired RNA and ATAC cells be matched (shared latent space)? | done |
| core | [E3.3](./multiomics-chromatin/E3.3-chromatin-predicts-response/) | multiomics-chromatin | Does baseline chromatin predict which cells respond to a TF knockout? | done (not supported) |
| core | [E4.1 / E4.2](./perturbation-and-causality/E4.1-context-conditioned-perturbation/) | perturbation-and-causality | Direct test of the hypothesis: does ATAC context reduce OOD error? (null result) | done (H rejected; E4.2 exploratory) |
| supporting | [E3.4](./multiomics-chromatin/E3.4-atac-to-rna-within-type/) | multiomics-chromatin | ATAC to RNA within a cell type on an unseen site. | done (H rejected, small real signal) |
| prerequisite | [E2.1](./foundation-models/E2.1-mini-scgpt-vs-pca/) | foundation-models | RNA backbone: tiny scGPT versus PCA. | done (mini) |
| prerequisite | [E2.2](./foundation-models/E2.2-finetune-vs-lora/) | foundation-models | Fine-tuning versus baselines for the RNA backbone. | done (H rejected) |
| prerequisite | [E1.1](./measurement-and-batch-effects/E1.1-integration-without-erasing-disease/) | measurement-and-batch-effects | Integration without erasing signal. | done (minimal) |

## Not yet run for this proposal

- Pre-train or fine-tune an RNA+ATAC model with a shared latent space (not started).
- Perturb-Multiome evaluation with the E4.7 split ladder (not started).
