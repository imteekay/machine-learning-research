import argparse, json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from activepert_mini.core import prior_kernel, gp_fit_predict, select, centered_pearson
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results/E6.5"; out.mkdir(parents=True, exist_ok=True)
d44 = root.parents[1] / "perturbation-and-causality" / "E4.4-target-or-shortcut" / "data"

def load(path):
    A = ad.read_h5ad(path); o = A.obs.copy(); o["gene"] = [i.split("_")[1] for i in o.index]
    X = np.asarray(A.X, dtype=np.float32); X[~np.isfinite(X)] = 0
    names = A.var.gene_name.values
    act = (~o.gene.str.contains("non-targeting")) & (o.energy_test_p_value <= 0.001) & (o.num_cells_filtered >= 25) & o.gene.isin(names)
    df = pd.DataFrame(X[act.values]); df["gene"] = o.gene[act].values
    D = df.groupby("gene").mean(); return D.index.values, D.values.astype(np.float32), names

pk, DK, nk = load(d44 / "k562_gwps_bulk.h5ad"); pr, DR, nr = load(d44 / "rpe1_bulk.h5ad")
shared_p = np.intersect1d(pk, pr); shared_g = np.intersect1d(nk, nr)
ik = pd.Series(range(len(pk)), pk)[shared_p].values; ir = pd.Series(range(len(pr)), pr)[shared_p].values
ck = pd.Series(range(len(nk)), nk)[shared_g].values; cr = pd.Series(range(len(nr)), nr)[shared_g].values
Y = DK[ik][:, ck]; F = DR[ir][:, cr]
top = np.argsort(-Y.var(0))[:2000]; Y = Y[:, top]; F = F[:, np.argsort(-F.var(0))[:2000]]
N = len(Y); print("shared active perturbations", N, "genes", Y.shape[1], flush=True)
K_real = prior_kernel(F); K_shuf = prior_kernel(F[np.random.default_rng(99).permutation(N)])
start, step, maxn = (50, 50, 300) if a.quick else (50, 50, 600)
strategies = {"random": ("random", K_real), "variance": ("variance", K_real), "kcenter": ("kcenter", K_real), "variance_shuffled_prior": ("variance", K_shuf)}
rows = []
for seed in range(2 if a.quick else 5):
    rng = np.random.default_rng(seed); perm = rng.permutation(N); te = perm[: int(0.25 * N)]; pool0 = perm[int(0.25 * N):]
    init = pool0[:start]
    for name, (strat, Ksel) in strategies.items():
        r2 = np.random.default_rng(seed + 1000); lab = list(init)
        while True:
            # evaluation always uses the REAL prior kernel (the selection kernel is what is ablated)
            mean, _ = gp_fit_predict(K_real, Y, np.array(lab), te)
            mu = Y[lab].mean(0); cp = centered_pearson(mean, Y[te], mu)
            rows.append({"seed": seed, "strategy": name, "n_labelled": len(lab), "centered_pearson": float(np.median(cp)),
                         "mse": float(((mean - Y[te]) ** 2).mean())})
            if len(lab) >= maxn: break
            pool = np.setdiff1d(pool0, lab)
            lab += list(select(strat, Ksel, Y, np.array(lab), pool, step, r2))
    print("seed", seed, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "curves.csv", index=False)
cur = df.groupby(["strategy", "n_labelled"]).centered_pearson.agg(["mean", "std"]).reset_index()
# labels needed to match random's accuracy at the largest budget
final_random = cur[(cur.strategy == "random") & (cur.n_labelled == maxn)]["mean"].iloc[0]
need = {}
for s in strategies:
    c = cur[cur.strategy == s]; ok = c[c["mean"] >= final_random]; need[s] = int(ok.n_labelled.min()) if len(ok) else None
mid = maxn // 2 if maxn % 100 == 0 else 150
paired = {}
for s in ["variance", "kcenter", "variance_shuffled_prior"]:
    for n_ in [150, 300]:
        x = df[(df.strategy == s) & (df.n_labelled == n_)].set_index("seed").centered_pearson; y_ = df[(df.strategy == "random") & (df.n_labelled == n_)].set_index("seed").centered_pearson
        if len(x): paired[f"{s}_minus_random@{n_}"] = {"mean_diff": float((x - y_).mean()), "per_seed": [float(v) for v in (x - y_).values]}
res = {"n_perturbations": int(N), "n_genes": int(Y.shape[1]), "random_final_centered_pearson": float(final_random), "max_budget": maxn,
       "labels_needed_to_match_random_final": need, "curves": cur.round(4).to_dict("records"), "paired_vs_random": paired}
json.dump(res, open(out / ("quick.json" if a.quick else "confirmatory.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5, 3.5))
for s in strategies:
    c = cur[cur.strategy == s]; ax.errorbar(c.n_labelled, c["mean"], c["std"], label=s, capsize=2)
ax.set_xlabel("labelled perturbations"); ax.set_ylabel("held-out centered Pearson"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(out / "e65_curves.png", dpi=130)
print(json.dumps({k: res[k] for k in ["n_perturbations", "random_final_centered_pearson", "labels_needed_to_match_random_final", "paired_vs_random"]}, indent=1))
