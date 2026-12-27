# E4.8 code notes

Re-implementation of the transport + operator idea from [Zo-1](../../../02-paper-notes/zo1-retrieval-not-pretraining.md). Write-up: [README](./README.md).

- `src/zo1_mini/core.py`: donor average, closed-form operator (per-gene diagonal ridge + rank-r ridge correction), centered Pearson scores, prediction-norm and donor-agreement reliability scores, selective-prediction gain, bootstrap CI.
- `scripts/build_pseudobulk.py`: streams the Nadig HepG2 / Jurkat raw h5ad from GEO over HTTP (never stored) and writes Replogle-style z-normalised pseudobulk to `data/`.
- `scripts/run_e48.py`: leave-one-line-out run; `--quick` is the pilot (400 perturbations, 1 repeat) and writes to `results/pilot/`, the full run to `results/confirmatory/`.
- `scripts/make_figure.py`: accuracy-coverage and per-line bar figure.
- `tests/test_core.py`: synthetic world where truth is a gene-wise rescaling of donors.

K562 and RPE1 inputs are read from `../E4.4-target-or-shortcut/data/` (see its CODE.md for the two figshare downloads).

```bash
uv sync && uv run pytest
uv run python -I scripts/build_pseudobulk.py hepg2    # ~7 min, 145k cells
uv run python -I scripts/build_pseudobulk.py jurkat   # ~11 min, 263k cells
uv run python -I scripts/run_e48.py --quick
uv run python -I scripts/run_e48.py
uv run --with matplotlib python -I scripts/make_figure.py
```
