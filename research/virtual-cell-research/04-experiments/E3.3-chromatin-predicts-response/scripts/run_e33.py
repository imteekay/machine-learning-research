import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from chromresp_mini.analysis import analyze_tf, bh
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
out = root / "results"; out.mkdir(exist_ok=True)
G = sp.load_npz(root / "data/gex.npz").tocsr().astype(np.float32); A = sp.load_npz(root / "data/atac.npz").tocsr()
obs = pd.read_parquet(root / "data/obs.parquet"); feat = np.load(root / "data/features.npz")
genes = feat["genes"]
tot = np.asarray(G.sum(1)).ravel().clip(1)
Z = np.log1p(G.multiply(1e4 / tot[:, None]).toarray()).astype(np.float32)
obs = obs.assign(celltype=obs.new_CellType.astype(str), depth=obs.nCount_RNA.astype(float))
tfs = sorted(set(obs.target) - {"NT"})
if a.quick: tfs = tfs[:3]
rows = []
for tf in tfs:
    if tf not in genes: print("skip", tf); continue
    t = time.time()
    r = analyze_tf(Z, A, obs, int(np.where(genes == tf)[0][0]), np.random.default_rng(a.seed), n_null=50 if a.quick else 200, tf_name=tf)
    r["tf"] = tf; rows.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, round(time.time() - t), "s", flush=True)
df = pd.DataFrame(rows).set_index("tf")
resp = df[(df.cohen_d >= 0.3) & (df.n_ko_eval >= 100) & df.p.notna()].copy()
resp["q"] = bh(resp.p.values)
df.to_csv(out / f"per_tf_seed{a.seed}.csv"); resp.to_csv(out / f"responsive_seed{a.seed}.csv")
pos = (resp.q < 0.05) & (resp.sign > 0)
summ = {"n_tf": len(df), "n_responsive": len(resp), "frac_q<0.05_positive": float(pos.mean()), "n_significant_positive": int(pos.sum()),
        "n_significant_negative": int(((resp.q < 0.05) & (resp.sign < 0)).sum()),
        "median_partial_r2": float(resp.partial_r2.median()), "median_null_r2": float(resp.null_mean.median()),
        "median_partial_r2_own_atac": float(resp.partial_r2_own_atac.median()),
        "median_partial_r2_baseline_rna": float(resp.partial_r2_baseline_rna.median()),
        "H_holds": bool(pos.mean() >= 0.5 and resp.partial_r2.median() >= 0.01)}
(out / f"summary_seed{a.seed}.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
