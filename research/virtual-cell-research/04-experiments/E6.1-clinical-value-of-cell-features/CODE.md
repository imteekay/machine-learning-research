# clinval-mini

Patient-level evaluation of cell-state features for checkpoint-blockade response (Sade-Feldman melanoma, pre-treatment). Write-up: [E6.1](./README.md).

- `features.py`: `Cohort` (patient pseudobulk, clinical, IFN-γ score, Geneformer means) and `build` (fold-internal PCA and k-means composition). `evaluate.py`: repeated patient-level CV, bootstrap over patients, paired ΔAUROC, calibration, permutation null.
- `scripts/prepare.py`: parses the GEO files, keeps pre-treatment cells and genes in ≥ 1% of cells, embeds with frozen Geneformer V1-10M (reads E2.2's weights and dictionaries). `scripts/run_e61.py`: all feature sets (about 25 min).

```bash
mkdir -p data/raw && cd data/raw && B=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120575/suppl
curl -sLO $B/GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz && curl -sLO $B/GSE120575_patient_ID_single_cells.txt.gz && cd ../..
uv sync && uv run pytest && uv run python -I scripts/prepare.py && uv run python -I scripts/run_e61.py
```
