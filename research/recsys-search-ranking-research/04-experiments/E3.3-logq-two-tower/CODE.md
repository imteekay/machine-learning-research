# Code

Python 3.9.12, numpy 2.0.2, scikit-learn 1.6.1 (not used), scipy and matplotlib for analysis only. No PyTorch.

```
cd research/recsys-search-ranking-research/04-experiments/E3.3-logq-two-tower
python3 test_gradients.py            # finite-difference check (or: python3 -m pytest -q test_gradients.py)
python3 run.py --quick               # smoke test, about 12 s, writes results/results_quick.json
python3 run.py                       # full run, 5 seeds, about 135 s, writes results/results.json
python3 analyze.py > results/analysis.txt   # paired CIs, table, results/arms.png
python3 posthoc_tau.py               # post hoc grid-edge check (about 1 min)
```

Files: `twotower.py` (towers, loss, Adam, streaming estimator), `synth_data.py`, `evaluate.py`, `run.py`, `analyze.py`. Seeds: data seed s, init seed s+1000, batch order seed s+2000, tuning seeds 100/101. Measured full-run elapsed time: 135 s.
