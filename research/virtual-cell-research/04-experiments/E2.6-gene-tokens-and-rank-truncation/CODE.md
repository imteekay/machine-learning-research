# gene-tokens-mini

Rank-truncated cell sentences vs HVG+PCA for annotation, controls, and a gene-symbol tokenizer audit. Write-up: [E2.6](./README.md).

- `core.py`: `cpm_log1p`, `top_k_sentences`, `shuffle_order`, `sentence_matrix`, `hvg_pca`, `svd_embed`, `knn_predict`, `paired_bootstrap`, `multi_token_share`.
- `scripts/build_data.py`: Census lung sample (about 25 minutes, needs network; writes `data/pool.npz` 1.3 GB and `data/pool_obs.parquet`, both gitignored).
- `scripts/run_e26.py`: probes, bootstrap, tokenizer audit, figure; about 3 minutes on CPU; `--quick` for a 15% pilot.

```bash
uv sync && uv run pytest
uv run python -I scripts/build_data.py
uv run python -I scripts/run_e26.py
```
