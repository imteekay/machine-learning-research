# cfdna-planted-mini

Fully synthetic cfDNA experiment with a planted tumor signal and an injected batch shortcut. Write-up: [D0](./README.md).

- `simulate.py`: `build_structure` (fixed planted tumor/batch feature sets), `WorldParams` (gains, batch strength *s*, error correlation ρ), `simulate_samples`, `make_cohort` (label–batch confounding via `p_case_in_A`; reversed test = `1 - c`), `null_pool`.
- `models.py`: `fit_model` (logistic regression / gradient boosting / MLP, per view or fused; operating threshold from held-out training negatives), `fit_stacking`.
- `evaluate.py`: `sens_at_spec` (also returns realized specificity), `auc`, `detection_limit`, `mean_ci`, `bootstrap_sens_ci`.
- `interpret.py`: single-feature and group mean-ablation, random same-size null groups, hidden-layer batch probe.
- `scripts/run_d0.py`: stages 2–6 (detection limits, reversed-batch ladder, fusion, interpretability, sample-size table) with pre-registered thresholds at the top; writes `results/stage*.csv`, `results/summary.json`.
- `tests/`: generator sanity (shapes, determinism, tumor fraction scaling, batch affects only batch features), controls (shuffled labels and *tf* = 0 give chance, no batch effect ⇒ reversed = unreversed), the shortcut is exposed by reversal.

```bash
uv sync && uv run pytest
uv run python -I scripts/run_d0.py --stage all --quick   # pilot, seeds 1000-1004, about 1 minute
uv run python -I scripts/run_d0.py --stage all           # confirmatory, seeds 0-19, about 3 minutes
```

No data to download; the confirmatory run is deterministic given the seeds.
