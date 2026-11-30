# shortcut-mini

Systema-style evaluation of unseen-perturbation prediction on Replogle pseudobulk. Write-up: [E4.4](./README.md).

- `core.py`: `fit_predict(D, gi, train, test, method)` for `mean`, `ridge`, `knn`, `shuffled` (the response embedding of a perturbation is its target gene's response to the training perturbations); `scores` (raw, centered, centered top-50, own gene excluded); `max_similarity`.
- `scripts/run_e44.py`: 5-fold × 3 CV over perturbations, RPE1 cross-line reference, stratified summaries. About 1 minute.

```bash
uv sync && uv run pytest
mkdir -p data && cd data
curl -L -o k562_gwps_bulk.h5ad https://ndownloader.figshare.com/files/35773217   # 375 MB
curl -L -o rpe1_bulk.h5ad https://ndownloader.figshare.com/files/35775512        # 95 MB
cd .. && uv run python -I scripts/run_e44.py
```
