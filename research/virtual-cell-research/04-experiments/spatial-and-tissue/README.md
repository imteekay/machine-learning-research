# Spatial and tissue

**Domain question.** Does tissue context (niches, neighbours, marker panels) add information beyond the cell, and does it generalize to unseen tissue?

**Used by proposals:** (future PhD scope; no current proposal). See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Spatial niches; Tissue and tumor microenvironment).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E5.1](./E5.1-niche-context/) | Does niche context add information beyond cell type? | done (synthetic) | `nicheformer_mini` |
| [E5.2](./E5.2-bystander-effects/) | Do knockout lesions change unperturbed neighbours (Perturb-map)? | done (not supported; exploratory pathway hint) | `bystander_mini` |
| [E5.3](./E5.3-cross-tissue-niches/) | Does a niche model generalize to unseen tissues? | done | `novae_mini` |
| [E5.4](./E5.4-masked-spot-gcn-vs-smoothing/) | Does a masked-spot GCN beat spatial smoothing on Visium? | done (H rejected) | `maskedspot_mini` |
| [E5.5](./E5.5-vm2-marker-panel-robustness/) | Does VirTues-M2 degrade more gracefully than a mean-intensity baseline when markers are removed? | done (supported in 2 of 3 crops; 3 images only) | `panelrobust_mini` |
