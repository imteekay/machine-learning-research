# data-gallery

- `generators.py`: `fragment_hist`, `end_motifs`, `bin_coverage`, `methylation_beta`, `methylation_counts`, `cfrna_counts`, `protein_npx`, `cell_mixture`, `log_cpm`, `describe`. `shift` argument injects a batch/center effect on the natural scale of each view.
- `profiles.py`: `zeng_like`, `finaledb_like`, `spotmas_like`, `tao_like`, `olink_like` (sizes and views from the proposal's dataset table).
- `scripts/make_gallery.py`: figures and summary table into `outputs/`.
- `tests/`: shapes, determinism, tumor effect direction, beta in [0,1], cell fractions sum to 1, zero inflation.
