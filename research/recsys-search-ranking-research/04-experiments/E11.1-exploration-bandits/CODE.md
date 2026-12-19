# Code

```
cd 04-experiments/E11.1-exploration-bandits
python3 test_bandits.py          # or: python3 -m pytest test_bandits.py   (6 tests, ~seconds)
python3 run.py --quick           # smoke, ~10 s (writes results/*_quick.*)
python3 run.py                   # full, ~107 s -> results/results.json, results/summary.png
```
Versions: Python 3.9.12, numpy 2.0.2, scikit-learn 1.6.1 (not used by the code), matplotlib for the figure. CPU only. Full-run elapsed: 107.5 s.
Files: `world.py` (simulator), `policies.py` (all policies, hybrid LinUCB via Schur complement), `sim.py` (runner + metrics), `replay.py`, `run.py`, `test_bandits.py`.
Seeds: tuning 10000+, final 0..99, replay 50000+; policy RNG = seed+777.
