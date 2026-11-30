# batchleak-mini

Zero-shot embedding comparison: cell-type kNN purity vs within-type assay leakage. Write-up: [E2.5](./README.md).

- `core.py`: `pca_embedding`, `knn_indices`, `bio_score`, `batch_leak`.
- `scripts/run_e25.py`: embeds the E2.2 test pool with PCA, Geneformer frozen and random-init; metrics, bootstrap, figure. Needs E1.2's `data/pool.npz` and E2.2's `data/test.npz` and `data/geneformer/` (see their CODE.md). About 10 minutes on MPS; `--quick` for a 1,500-cell pilot.

```bash
uv sync && uv run pytest
uv run python -I scripts/run_e25.py
```
