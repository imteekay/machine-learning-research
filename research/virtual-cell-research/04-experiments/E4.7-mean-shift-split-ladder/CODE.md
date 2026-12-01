# meanshift-ladder

Ridge-on-residual vs mean-shift prior along a split ladder on Tahoe-100M pseudobulk. Write-up: [E4.7](./README.md).

- `core.py`: `make_deltas`, `morgan_embedding`, `make_split`, `build_priors` (leave-one-out), `features`, `fit_ridge`, `predict_ridge`, `pearson_rows`, `gene_sets`, `systema_center`, `boot_ci`.
- `scripts/build_data.py`: streams every 8th Tahoe shard from Hugging Face (about 24 minutes with 4 workers, about 600 MB written to the gitignored `data/`; shard files are deleted after use).
- `scripts/run_e47.py`: 4 rungs x 3 splits, bootstrap, decision rules, figure; about 1 minute. `--wide` widens the ridge alpha grid.

```bash
uv sync && uv run pytest
uv run python -I scripts/build_data.py
uv run python -I scripts/run_e47.py
```
