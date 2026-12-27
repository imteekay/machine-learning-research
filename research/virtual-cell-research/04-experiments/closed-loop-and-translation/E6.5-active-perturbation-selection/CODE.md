# activepert-mini

Active selection of perturbations with a cross-line prior kernel. Write-up: [E6.5](./README.md).

- `core.py`: `prior_kernel`, `gp_fit_predict`, `select` (random, variance, kcenter), `centered_pearson`.
- `scripts/run_e65.py`: learning curves for 4 strategies × 5 seeds. About 25 seconds; `--quick` for a pilot. Reads E4.4's `data/k562_gwps_bulk.h5ad` and `data/rpe1_bulk.h5ad` (download commands in E4.4's CODE.md).

```bash
uv sync && uv run pytest
uv run python -I scripts/run_e65.py
```
