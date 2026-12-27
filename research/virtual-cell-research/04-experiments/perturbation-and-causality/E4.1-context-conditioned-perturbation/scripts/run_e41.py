"""E4.1 / E4.2 on Perturb-Multiome. Reads E3.3's prepared data. Usage: run_e41.py [--seed N]"""
import argparse, json, pickle
from pathlib import Path

import numpy as np, pandas as pd, scipy.sparse as sp

from ctxpert_mini.experiment import ceiling, compare, run
from ctxpert_mini.models import MODELS
from ctxpert_mini.world import build_world

root = Path(__file__).resolve().parents[1]
data = root.parents[1] / "multiomics-chromatin" / "E3.3-chromatin-predicts-response" / "data"
out = root / "results"; out.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()

G = sp.load_npz(data / "gex.npz").tocsr(); A = sp.load_npz(data / "atac.npz").tocsr()
obs = pd.read_parquet(data / "obs.parquet"); genes = np.load(data / "features.npz")["genes"]
w, aux = build_world(G, A, obs, genes)
print(len(w.tfs), "TFs;", len(w.ctxs), "contexts;", len(w.pairs()), "observed pairs", flush=True)
res = {}
frames = []
for kind in ("unseen_tf", "unseen_ctx"):
    df = run(w, aux, kind, a.seed); frames.append(df)
    res[kind] = {m: {k: float(df[df.model == m][k].mean()) for k in ("pearson_top50", "pearson_centered", "mae", "rel_edist")} for m in MODELS}
    res[kind]["tests"] = [compare(df, x, y, met) for met in ("pearson_top50", "pearson_centered", "mae", "rel_edist")
                          for x, y in (("ridge_rna_atac", "ridge_rna"), ("ridge_atac", "ridge_rna"), ("ridge_rna_atac", "ctx_mean"), ("ridge_rna", "ctx_mean"), ("ridge_rna", "global_mean"))]
    print(kind); print(pd.DataFrame(res[kind]).drop("tests", axis=1, errors="ignore").T.round(3) if False else pd.DataFrame({m: res[kind][m] for m in MODELS}).T.round(3), flush=True)
rel = ceiling(w, aux, np.random.default_rng(a.seed), w.pairs())
res["noise_ceiling_pearson_top50"] = float(np.mean(list(rel.values())))
pd.concat(frames).to_parquet(out / f"per_pair_seed{a.seed}.parquet")
json.dump(res, open(out / f"e41_seed{a.seed}.json", "w"), indent=1)
print("noise ceiling", res["noise_ceiling_pearson_top50"])
