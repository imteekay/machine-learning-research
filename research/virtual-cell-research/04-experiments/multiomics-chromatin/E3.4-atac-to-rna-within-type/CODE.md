# atac2rna-mini

Within-cell-type ATAC → RNA prediction across unseen sites. Write-up: [E3.4](./README.md).

- `core.py`: `lognorm_counts`, `type_means`, `residualise`, `gene_corr`, `ridge_fit_predict`.
- `scripts/run_e34.py`: leave-one-site-out, 4 folds, 7 methods, figure. About 1 minute; `--quick` for a pilot. Reads E3.2's cached `data/bmmc_*.npz` (build it with E3.2's `run_e32.py`, see its CODE.md).

```bash
uv sync && uv run pytest
uv run python -I scripts/run_e34.py
```
