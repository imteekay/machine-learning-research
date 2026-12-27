# curation-mini

Learning curves for three training corpora (A_het, A_qc, B_uniform) from CELLxGENE Census blood. Write-up: [E1.2](./README.md).

- `sampling.py`: label mapping (Cell Ontology name → 7 classes), donor split, capped sampling, deterministic pools.
- `models.py`: `lognorm`, `qc_mask`, `Annotator` (HVG 2000 → PCA 50 → LR or MLP, fit on the corpus only).
- `scripts/build_data.py`: obs query + fetch of 139k cells on a 5,000-gene panel (about 50 min, 1.1 GB, `data/` is gitignored). `scripts/run_e12.py`: all corpora, sizes, seeds, bootstrap.

```bash
uv sync && uv run pytest
uv run python -I scripts/build_data.py
uv run python -I scripts/run_e12.py        # ~10 min; --quick for a smoke test
```
