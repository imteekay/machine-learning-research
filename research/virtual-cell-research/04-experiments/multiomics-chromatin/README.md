# Multiomics and chromatin

**Domain question.** Is ATAC information regulatory, can paired cells be matched across modalities, and does chromatin predict response?

**Used by proposals:** multiomics, unified. See the `proposal-*.md` files in [04-experiments](../README.md#proposals).

**Cross-experiment findings:** [LEARNINGS.md](../LEARNINGS.md) (sections: Chromatin).

| ID | Question | Status | Code package |
|---|---|---|---|
| [E3.1](./E3.1-atac-regulatory-info/) | Is the ATAC information regulatory? | done | `get_mini` |
| [E3.2](./E3.2-rna-atac-alignment/) | Can paired cells be matched across modalities? | done | `scclip_mini` |
| [E3.3](./E3.3-chromatin-predicts-response/) | Does baseline chromatin predict which cells respond to a TF knockout? | done (not supported) | `chromresp_mini` |
| [E3.4](./E3.4-atac-to-rna-within-type/) | Does ATAC predict RNA within a cell type on an unseen site? | done (H rejected, small real signal) | `atac2rna_mini` |
