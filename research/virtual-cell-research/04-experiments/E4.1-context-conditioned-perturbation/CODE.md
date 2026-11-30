# ctxpert-mini

Context-conditioned perturbation prediction with and without ATAC (Perturb-Multiome GSE274113). Write-up: [E4.1 / E4.2](./README.md).

- `world.py`: `build_world` makes pseudobulk Δ per (TF, cell type × day) over a 500-gene panel, the perturbation embedding (NT co-expression of the TF) and the RNA / ATAC context embeddings (NT cells only).
- `models.py`: `predict` for global mean, context mean and ridge on [p, c, p⊗c] (+ context-level base, alpha by inner leave-one-TF-out CV) with perturbation-only, RNA, ATAC and RNA + ATAC context.
- `metrics.py`: Pearson on top-DE genes, centered Pearson, MAE, unbiased energy distance.
- `experiment.py`: `splits` (unseen TF, unseen context), `run`, `ceiling` (split-half), `compare` (paired Wilcoxon and bootstrap CI).
- `scripts/run_e41.py --seed N`: runs both splits (about 50 s). `scripts/run_e42.py`: stratifies the gain by TF class and cell type and fits the mixed model.

It reads the arrays prepared by E3.3 (`../E3.3-chromatin-predicts-response/data`, run that experiment's `prepare.py` first).

```bash
uv sync && uv run pytest
for s in 0 1 2; do uv run python -I scripts/run_e41.py --seed $s; done
uv run python -I scripts/run_e42.py
```
