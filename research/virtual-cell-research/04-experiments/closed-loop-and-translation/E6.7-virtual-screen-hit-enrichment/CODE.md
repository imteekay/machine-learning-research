# hit-enrichment

Virtual-screen hit enrichment (precision@20 per cell line, enrichment over random) on Tahoe-100M pseudobulk. Write-up: [E6.7](./README.md).

- `core.py`: `PROGRAM`, `program_columns`, `program_score`, `hit_threshold`, `screen_precision`, `hit_rate_curve`, `enrichment`, `morgan_bits`, `tanimoto_knn_scores`.
- `scripts/run_e67.py`: reuses E4.7's `data/pseudobulk.npz` and its `meanshift_ladder` code (path import); 2 regimes x 3 splits; about 1 minute. Run E4.7's `build_data.py` first.

```bash
uv sync && uv run pytest
uv run python -I scripts/run_e67.py
```
