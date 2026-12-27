"""E2.2: learning curves over label budgets for PCA-LR, frozen probe, full FT, LoRA and scratch."""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from peft_mini.train import fit, predict, embed_frozen, probe
from peft_mini.baseline import Annotator

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results"; out.mkdir(exist_ok=True)
tr, te = np.load(root / "data/train.npz"), np.load(root / "data/test.npz")
labs = sorted(set(tr["y"])); enc = {l: i for i, l in enumerate(labs)}
ytr = np.array([enc[v] for v in tr["y"]]); yte = np.array([enc[v] for v in te["y"]])
# counts for the PCA baseline come from the E1.2 pool (same cells, same panel)
e12 = root.parents[1] / "measurement-and-batch-effects" / "E1.2-curation-vs-size" / "data"
z = np.load(e12 / "pool.npz", allow_pickle=True)
X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
Xtr, Xte = X[tr["idx"]], X[te["idx"]]
EP = {100: 10, 300: 10, 1000: 8, 3000: 4, 8000: 2}
sizes = [100, 300] if a.quick else [100, 300, 1000, 3000, 8000]
LR = {"full": 1e-4, "lora": 1e-3, "scratch": 1e-4}
print("embedding frozen model...", flush=True)
Etr, Ete = embed_frozen(tr["tok"]), embed_frozen(te["tok"])
rows, preds = [], {}
def rec(seed, n, method, p, extra=0.0, ntrain=0):
    r = {"seed": seed, "n": n, "method": method, "f1": f1_score(yte, p, average="macro"),
         "acc": float((p == yte).mean()), "trainable": ntrain, "secs": extra}
    rows.append(r); preds[f"{method}|{n}|{seed}"] = p
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pd.DataFrame(rows).to_csv(out / "learning_curves.csv", index=False)
for n in sizes:
    for seed in ([0, 1, 2] if n <= 1000 else [0, 1]):
        if a.quick and seed > 0: continue
        idx = np.random.default_rng(1000 * seed + n).choice(len(ytr), n, replace=False)
        rec(seed, n, "pca_lr", Annotator("lr", seed=seed, n_pc=min(50, n - 1)).fit(Xtr[idx], ytr[idx]).predict(Xte))
        rec(seed, n, "frozen_lr", probe(Etr[idx], ytr[idx], Ete, seed))
        for mode in ["full", "lora", "scratch"]:
            t = time.time()
            m, nt = fit(mode, tr["tok"][idx], ytr[idx], len(labs), seed, EP[n], LR[mode])
            rec(seed, n, mode, predict(m, te["tok"]), time.time() - t, nt)
df = pd.DataFrame(rows)
g = df.groupby(["n", "method"]).f1.agg(["mean", "std", "count"]).round(3); print(g.to_string()); g.to_csv(out / "summary.csv")
np.savez(out / "preds.npz", yte=yte, donor=te["donor"], assay=te["assay"], **preds)
