# Code
- Env: Python 3.9.12, numpy 2.0.2, scikit-learn 1.6.1 (not used), pytest 8.4.2. No PyTorch.
- Tests: `python3 test_rerankers.py` (or `python3 -m pytest test_rerankers.py`)
- Smoke: `python3 run.py --quick` (~11 s) -> results/results_quick.json
- Full: `python3 run.py` (~142 s) -> results/results.json
- Files: `sim.py` (world, ground-truth utility, metrics), `rerankers.py` (pointwise, MMR, DPP incremental Cholesky, calibrated, demand balance), `run.py` (tuning, eval, pre-registered rules).
- Seeds: tuning 100-102, eval 0-5; all noise derived from seeds.
