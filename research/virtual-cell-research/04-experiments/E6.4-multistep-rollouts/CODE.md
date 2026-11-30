# rollout-mini

Multi-step rollouts on the Perturb-Multiome time course. Write-up: [E6.4](./README.md).

- `core.py`: `energy_distance` (unbiased), `ot_pairs` (exact OT matching), `OneStep` + `fit_onestep` + `rollout_onestep`, `JEPA` + `fit_jepa` (EMA target encoder, variance term) + `rollout_jepa` (latent recursion, ridge decoder).
- `scripts/run_e64.py`: 5 folds holding out 4 TFs each, 2 seeds, baselines, per-horizon energy distance, KO-specific gene correlation, decode-encode floor. About 2 minutes.
- Reads the RNA arrays prepared by E3.3 (`../E3.3-chromatin-predicts-response/data/`; run that experiment's `scripts/prepare.py` first).

```bash
uv sync && uv run pytest
uv run python -W ignore -I scripts/run_e64.py
```
