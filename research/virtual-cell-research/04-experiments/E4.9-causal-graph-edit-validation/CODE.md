# E4.9 code and reproduction

Run from this directory. The run uses CPU only with the existing CPython 3.9.12 and NumPy 2.0.2 environment. It needs no downloads, GPU, external services or dataset files.

```bash
python3 -B -m unittest -v
python3 -B benchmark.py --quick
python3 -B benchmark.py
```

- `benchmark.py`: DAG sampler and corruption, cached node-wise OLS, two-edit selectors, independent outcome generator, graph-level metrics and paired bootstrap.
- `test_benchmark.py`: clean-graph effects, fitting and clamping, legal edits and budget, target isolation, and deterministic replay.
- `results/pilot/`: smoke run only (8 graphs). `results/confirmatory/`: fixed confirmatory run (160 graphs).
- Each `per_graph.csv` records the seed, arm, target assignments and metrics. `summary.json` records means, intervals, decision and runtime. Re-running overwrites the corresponding result files. Elapsed time is expected to change; numeric results may differ slightly across floating-point implementations and versions.
