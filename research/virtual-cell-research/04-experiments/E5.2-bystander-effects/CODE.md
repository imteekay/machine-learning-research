# bystander-mini

Ring-wise bystander effects of knockout lesions in Perturb-map Visium (GSE193460). Write-up: [E5.2](./README.md).

- `core.py`: `load_section` (10x h5, spot annotation, positions → µm), `ring_effects` (ring bystander mean minus far-field mean, per lesion label), `section_effect` (KO minus reference lesions), `pearson`, `skill`.
- `scripts/run_e52.py`: leave-one-section-out scores, 1,000-permutation null, TGF-β/stroma gene set analysis (about 1.5 minutes).

```bash
uv sync && uv run pytest
mkdir -p data/raw/x && cd data/raw && B=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193460/suppl
curl -LO $B/GSE193460_RAW.tar && tar -xf GSE193460_RAW.tar -C x && cd ../..
uv run python -I scripts/run_e52.py
```
