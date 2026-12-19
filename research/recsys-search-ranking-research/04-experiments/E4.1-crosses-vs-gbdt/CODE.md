# E4.1 code

- Python 3.9.12, numpy 2.0.2, scikit-learn 1.6.1, matplotlib (figure only). No PyTorch.
- Run from this directory:
  - `python3 test_gradients.py` (or `python3 -m pytest -q test_gradients.py`): finite-difference gradient checks for LR/MLP/MLP+bucket/DCN full+low-rank/DLRM, plus data invariants (<1 s)
  - `python3 run.py --quick`: smoke (2 seeds, 600 groups, 3 epochs, ~50 s, writes results/results_quick.json)
  - `python3 run.py`: full (6 seeds, 3 strengths, 8 arms), 295 s on the author's Mac CPU; writes results/results.json, results/ndcg5.png
- Files: `data.py` (synthetic data, split, metrics), `nn.py` (hand-written backprop models + Adam), `run.py` (tuning, rules, report), `test_gradients.py`.
- Seeding: dataset seed = seed; init `seed*100+config`; tuning draw `1000*seed+17` (identical for every arm).
