# CODE

- Python 3.9.12, numpy 2.0.2, scipy, scikit-learn 1.6.1 (not used beyond numpy/scipy), matplotlib. No torch.
- Run from this directory:
  - `python3 test_market.py` (or `python3 -m pytest test_market.py`): invariant tests (capacity 1, city locality, determinism, team-draft, A/A, CUPED variance).
  - `python3 run.py --quick`: smoke, about 1 s, writes `results/results_quick.json`.
  - `python3 run.py`: full, 200 reps x 3 regimes + 400 truth worlds each, about 18 s on a laptop CPU, writes `results/results.json` and `results/estimates.png`.
- Files: `market.py` (simulator, team-draft, ground truth), `estimators.py` (CR, LR, CUPED, cluster, interleave), `run.py` (replications, tables).
- Seeds: replications `default_rng([20261219, regime_id, rep])`; truth worlds `default_rng([99, regime_id, i])`.
- `results/results_prereg_2regimes.json` is the first full run (before the post hoc "tight" regime was added).
