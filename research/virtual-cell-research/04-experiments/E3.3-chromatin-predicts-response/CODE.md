# chromresp-mini

Per-TF test of whether baseline chromatin predicts per-cell knockout response (Perturb-Multiome, GSE274113). Write-up: [E3.3](./README.md).

- `analysis.py`: `analyze_tf` (discovery/evaluation split, program score, TF-dependent peaks, matched NT neighbours, partial R² with a matched random-peak null), `peak_z`, `partial_r2`, `bh`.
- `scripts/prepare.py`: reads reps 4, 8, 10, 16 from the GEO `.h5` files, merges peak calls into consensus regions, keeps 4,008 genes and 40,000 peaks (`data/` is gitignored, ~1.5 GB of raw downloads).
- `scripts/run_e33.py --seed N`: all TFs, about 1 minute per seed.

```bash
uv sync && uv run pytest
mkdir -p data/raw && cd data/raw && B=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE274nnn/GSE274113/suppl
curl -LO $B/GSE274113_annotated_metadata.csv.gz
for r in 4 8 10 16; do curl -L -o rep$r.h5 $B/GSE274113_rep${r}_filtered_feature_bc_matrix.h5; done
cd ../.. && uv run python -I scripts/prepare.py           # ~4 min
for s in 0 1 2; do uv run python -I scripts/run_e33.py --seed $s; done
```
