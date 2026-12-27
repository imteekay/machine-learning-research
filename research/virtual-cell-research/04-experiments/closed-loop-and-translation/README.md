# Closed loop and translation

**Domain question.** Can virtual-cell outputs guide experiments (active learning, screens) and add clinical value at the patient level?

**Used by proposals:** diagnostic (clinical-value framing), causal. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Virtual screens; Tissue and tumor microenvironment).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E6.1](./E6.1-clinical-value-of-cell-features/) | Do patient-level cell features add clinical value for checkpoint response? | done (not supported; internal validation, 19 patients) | `clinval_mini` |
| [E6.2](./E6.2-histology-to-expression/) | Can histology carry the virtual cell to patients? | done (synthetic) | `omiclip_mini` |
| [E6.3](./E6.3-active-learning-loop/) | Does closing the loop make discovery cheaper? | done | `loop_mini` |
| [E6.4](./E6.4-multistep-rollouts/) | Is the world model stable over multi-step rollouts (JEPA vs recursive)? | done (H rejected) | `rollout_mini` |
| [E6.5](./E6.5-active-perturbation-selection/) | Can a cross-line prior choose which perturbations to run next? | done (H supported) | `activepert_mini` |
| [E6.7](./E6.7-virtual-screen-hit-enrichment/) | Do virtual screens enrich for real hits once same-mechanism drugs are removed? | done (H rejected) | `hit_enrichment` |

Placement note: E6.2 (histology to expression) is here because its endpoint is patient-level translation.
