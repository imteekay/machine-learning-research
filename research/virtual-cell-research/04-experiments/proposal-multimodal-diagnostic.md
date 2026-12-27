# Experiments for the proposal: Multimodal blood-based models for early cancer detection

Proposal: [proposal.md](../00-plan/proposals/multimodal-diagnostic/proposal.md). **Question.** Does combining paired cfDNA views beat the best single view in a new cohort, and what does the fusion model encode and use?

Roles: **core** (tests the proposal's own question), **supporting** (evidence or method the proposal relies on), **prerequisite** (harness or baseline). One experiment can appear in several proposals; its single home is its domain folder.

| Role | Experiment | Domain | What it contributes | Status |
|---|---|---|---|---|
| core | [D0](./cfdna-diagnostics/D0-cfdna-planted-signal/) | cfdna-diagnostics | Validates the shared protocol (reversed batch, thresholds on training negatives, realized specificity), detection limits, fusion conditions, and the E3 ablation recipe on a planted signal. Proposal E0. | done (H1–H3 supported, H4 not supported at N=600; synthetic) |
| supporting | [E2.5](./measurement-and-batch-effects/E2.5-zero-shot-batch-leakage/) | measurement-and-batch-effects | Template for testing whether technical batch survives in an embedding. | done (H rejected) |
| supporting | [E1.1](./measurement-and-batch-effects/E1.1-integration-without-erasing-disease/) | measurement-and-batch-effects | Shows integration can erase a real disease signal: the signal-versus-batch trade-off behind the shortcut controls. | done (minimal) |
| supporting | [E4.4](./perturbation-and-causality/E4.4-target-or-shortcut/) | perturbation-and-causality | Target-or-shortcut evaluation design (shuffled and centered controls). | done (H supported, small effect) |
| supporting | [E4.6](./perturbation-and-causality/E4.6-delta-gap-norman/) | perturbation-and-causality | Baseline discipline: how large the gap over a simple baseline really is. | done (H1 supported, H2 rejected) |
| supporting | [E4.7](./perturbation-and-causality/E4.7-mean-shift-split-ladder/) | perturbation-and-causality | Split-difficulty ladder, the template for the proposal's cross-cohort / cross-cancer ladder. | done (H rejected) |
| supporting | [E2.3](./interpretability/E2.3-scfm-sae-pathways-vs-regulation/) | interpretability | SAE interpretability on a pretrained model: pathways versus expression patterns. | done (H1 rejected, H2 supported) |
| supporting | [E2.3a](./interpretability/E2.3a-glyph-mini-sae-concept-discovery/) | interpretability | Interpretability pipeline validated on synthetic ground truth, the same idea as D0's H4. | done |
| supporting | [E1.3](./measurement-and-batch-effects/E1.3-donor-reidentification/) | measurement-and-batch-effects | Identifiability of individuals in training data: relevant to patient-level cfDNA data handling. | done |
| supporting | [E6.1](./closed-loop-and-translation/E6.1-clinical-value-of-cell-features/) | closed-loop-and-translation | Patient-level clinical-value test with very few patients: the low-N regime the proposal plans for. | done (not supported; internal validation, 19 patients) |

## Not yet run for this proposal

- Proposal E1: cross-cohort benchmark on real open cohorts (not started).
- Proposal E2: fusion on real paired views (not started).
- Proposal E3: interpretability on a real fusion model, with the N check D0 asks for (not started).
- Proposal E4: leave-one-cancer-type-out transfer (not started).
- Semi-synthetic version of D0: inject the planted signal into real healthy cfDNA (not started).
