# Interpretability

**Domain question.** Does a sparse-autoencoder (or similar) pipeline recover real structure, with controls that tell known truth from expression patterns?

**Used by proposals:** diagnostic (E3 recipe), unified. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Gene regulation and perturbation (SAE items); ML and evaluation).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E2.3](./E2.3-scfm-sae-pathways-vs-regulation/) | Does a Geneformer SAE know pathways or only expression patterns? | done (H1 rejected, H2 supported) | `sae_real_mini` |
| [E2.3a](./E2.3a-glyph-mini-sae-concept-discovery/) | Does a Glyph-style pipeline recover known truth? | done | `glyph_mini` |
