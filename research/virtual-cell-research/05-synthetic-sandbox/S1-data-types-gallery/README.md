# S1: What does each data type in the multimodal-diagnostic proposal look like?

> **SYNTHETIC / MOCK. For learning only.** Generated data with assumed constants; not evidence about biology or a result for the proposal.

- **Mimics**: the views in the proposal's [Datasets](../../00-plan/proposals/multimodal-diagnostic/proposal.md) section: fragment lengths, end motifs, bin coverage / copy number, methylation (cfMeDIP counts and array/WGBS beta), cfRNA counts, plasma protein (Olink NPX).
- **Real knowledge used**: cfDNA mono-nucleosome peak near 167 bp with ~10 bp ripple; tumor fragments skew shorter; end motifs are compositional (sum to 1) with CC-starting motifs enriched; cfMeDIP counts are sparse and depth-dependent; array/WGBS beta is bimodal; plasma methylation is a mixture of cell types (mostly blood), tumor being one small component; cfRNA is low-input, over-dispersed counts; Olink gives log2 NPX with values censored at a limit of detection.
- **Assumed (my constants)**: peak widths, motif enrichment sizes, tumor gains, depth distributions, dropout rates, number of features per view, which proteins/genes shift.
- **Why it matters**: the representation decides the model. Counts need depth normalization, compositions need log-ratio treatment, beta needs logit, NPX is already log. Seeing sparsity and depth effects first tells me which normalizations and which baselines (short/long ratio, tumor-fraction proxy) to set up before fusion in E2.
- **What to look at**: `outputs/SYNTHETIC_*.png` (one per data type) and [`outputs/SYNTHETIC_summary.md`](./outputs/SYNTHETIC_summary.md) (shape, dtype, range, zero fraction). Key observations: 20% tumor fraction barely moves the fragment density, and CNV is flat below a few percent; the stage I-II regime (<1%) is therefore nearly invisible in any single view.
- **What NOT to conclude**: that real data have these magnitudes, that any view is "better", or that detection limits here transfer. Real shapes must be re-checked on real tables.
- **Run**: `uv sync && uv run pytest -q && uv run python -I scripts/make_gallery.py`

`src/data_gallery/generators.py` holds one generator per data type (shared signature `gen(n, tf, rng, depth, shift)`); `profiles.py` assembles dataset mimics used by [S2](../S2-cohort-confounding-tour/).
