# maskedspot-mini

Held-out-spot expression prediction on Visium. Write-up: [E5.4](./README.md).

- `core.py`: `neighbour_mean`, `kernel_smooth`, `GCN`/`fit_gcn`/`gcn_predict`, `gene_pearson`.
- `scripts/run_e54.py`: 5 random + 5 block holdouts, bootstrap, figure. About 1 minute on CPU; `--quick` for a pilot.

```bash
uv sync && uv run pytest
mkdir -p data && cd data
B=https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Posterior
curl -L -O $B/V1_Mouse_Brain_Sagittal_Posterior_filtered_feature_bc_matrix.h5
curl -L -O $B/V1_Mouse_Brain_Sagittal_Posterior_spatial.tar.gz && tar xzf V1_Mouse_Brain_Sagittal_Posterior_spatial.tar.gz
cd .. && uv run python -I scripts/run_e54.py
```
