"""E0.5: co-expression (observational) vs knockout effect (interventional), Dixit 2016 K562 TFs."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coexp_mini.io import load_dixit, load_collectri
from coexp_mini.preprocess import normalize, perturbation_matrix, qc_table
from coexp_mini.analysis import residualize, run_tf, auroc

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
root = Path(__file__).resolve().parents[1]
out = root / "results"; out.mkdir(exist_ok=True)
d = load_dixit(root / "data/raw", root / "data/cache.npz")
targets, P, ctrl_only = perturbation_matrix(d)
nz = normalize(d.counts, d.genes)
qc = qc_table(d)
C = np.log1p(qc[["umi", "n_genes"]].to_numpy())
R = residualize(nz.Z, C)
Zr = R  # interventional contrasts on depth-residualized z as well
Pd = np.asarray(P.todense())
single = Pd.sum(1) == 1
bins = pd.qcut(nz.mean_log, 10, labels=False, duplicates="drop").astype(int)
gidx = {g: i for i, g in enumerate(nz.genes)}
tri = load_collectri(root / "data/raw/collectri.tsv")
rng = np.random.default_rng(0)
rows, store = [], {}
for k, t in enumerate(targets):
    if t not in gidx: continue
    ko = single & (Pd[:, k] == 1)
    if ko.sum() < 50: continue
    r = run_tf(R, Zr, gidx[t], ko, ctrl_only, rng, n_null=50 if a.quick else 300, depth_bins=bins, top_n=200)
    prior = set(tri[tri.tf == t].target)
    pm = np.array([g in prior for g in nz.genes]); pm[gidx[t]] = False
    m = np.ones(len(pm), bool); m[gidx[t]] = False
    r["prior_auroc"] = auroc(pm[m].astype(float), r["resp"][m]) if pm.sum() >= 10 else np.nan
    r["n_prior"] = int(pm.sum())
    # confounding-style diagnostic: of top-50 co-expressed genes, how many respond to the KO
    store[t] = r
    rows.append({kk: v for kk, v in r.items() if kk not in ("obs", "delta", "resp")} | {"tf": t})
df = pd.DataFrame(rows).set_index("tf"); df.to_csv(out / "per_tf.csv")
ok = df
summ = {"n_tf_total": len(df), "n_tf_analysed": len(ok)}
for c in ["auroc", "spearman", "sign_acc", "prec_k", "prior_auroc"]:
    x = ok[c].dropna()
    summ[c] = {"median": float(x.median()), "n": int(len(x)),
               "wilcoxon_p_vs_null": float(stats.wilcoxon(x - (0.5 if c in ("auroc","sign_acc","prior_auroc") else (ok.base_rate.loc[x.index] if c=="prec_k" else 0))).pvalue) if len(x) > 5 else None}
summ["frac_tf_auroc_p<0.05"] = float((ok.auroc_p < 0.05).mean())
summ["frac_tf_auroc>0.6"] = float((ok.auroc > 0.6).mean())
summ["median_base_rate"] = float(ok.base_rate.median())
(out / "summary.json").write_text(json.dumps(summ, indent=1))
print(df.round(3).to_string()); print(json.dumps(summ, indent=1))
