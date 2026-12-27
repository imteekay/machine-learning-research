# Measurement and batch effects

**Domain question.** What does the assay measure, how much of the signal is technical (batch, depth, chemistry, donor identity), and do our corrections erase biology?

**Used by proposals:** diagnostic (shortcut/batch protocol), causal, unified. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Assay physics and count statistics; Human genetics in RNA and privacy; Technical variation: chemistry and QC).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E0.1](./E0.1-count-likelihoods/) | Which likelihood fits single-cell counts? | done | `scvi_mini` |
| [E1.1](./E1.1-integration-without-erasing-disease/) | Can integration remove batch without erasing disease signal? | done (minimal) | `scpoli_mini` |
| [E1.2](./E1.2-curation-vs-size/) | Does curation matter more than data size? | done (H rejected) | `curation_mini` |
| [E1.3](./E1.3-donor-reidentification/) | How identifiable are donors in your training data? | done | `privacy_mini` |
| [E2.5](./E2.5-zero-shot-batch-leakage/) | Do zero-shot scFM embeddings leave the technical batch behind? | done (H rejected) | `batchleak_mini` |

Placement note: E2.5 evaluates foundation-model embeddings but asks a measurement question (does the technical batch survive?), so it lives here.
