# deltagap-mini

Global vs delta metrics for double-perturbation prediction on Norman 2019. Write-up: [E4.6](./README.md).

- `core.py`: `fit_predict` (control, mean, additive, calib, ridge, shuffled) and `score_row` (global, delta, top-DE delta, MSE).
- `scripts/run_e46.py`: pseudobulk, 5-fold × 5 CV over doubles, paired bootstrap, figure. About 1 minute; `--quick` for a pilot.

```bash
uv sync && uv run pytest
mkdir -p data && curl -L -o data/norman.h5ad https://zenodo.org/records/7041849/files/NormanWeissman2019_filtered.h5ad   # 700 MB
uv run python -I scripts/run_e46.py
```
