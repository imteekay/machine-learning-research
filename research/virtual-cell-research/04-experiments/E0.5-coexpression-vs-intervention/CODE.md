# coexp-mini

Per-TF comparison of observational co-expression (control cells) with the knockout effect, Dixit 2016 K562 TF screen. Write-up: [E0.5](./README.md).

- `src/coexp_mini/io.py`, `preprocess.py`: copied from `perturbseq_mini` (E0.2).
- `src/coexp_mini/analysis.py`: depth residualization, `obs_corr`, `interventional` (Welch t + BH), `run_tf` (AUROC, sign agreement, precision@k, matched fake-TF null).
- `src/coexp_mini/synthetic.py`: SCM with a hidden confounder (tests).

## Run

```bash
uv sync
mkdir -p data/raw && cd data/raw
B=https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM2396nnn/GSM2396858/suppl/GSM2396858_k562_tfs_7
for s in .mtx.txt.gz _cbc_gbc_dict.csv.gz _cellnames.csv.gz _genenames.csv.gz; do curl -LO $B$s; done
curl -L "https://omnipathdb.org/interactions?datasets=collectri&genesymbols=yes&fields=type,curation_effort&license=academic" -o collectri.tsv
cd ../.. && uv run pytest && uv run python -I scripts/run_e05.py   # ~3 min
```
