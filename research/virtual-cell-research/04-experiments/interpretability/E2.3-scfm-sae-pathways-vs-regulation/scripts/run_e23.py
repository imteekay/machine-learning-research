"""E2.3: Hallmark enrichment and CollecTRI recovery for SAE / PCA / random units. Usage: run_e23.py [--quick]"""
import argparse, json
from pathlib import Path

import numpy as np, pandas as pd, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor

from sae_real_mini.assoc import boot_auprc, corr_matrix, cosine_scores, enrich_units, pearson_scores, residualize
from sae_real_mini.sae import encode, train_sae

root = Path(__file__).resolve().parents[1]; D = root / "data"; out = root / "results"; out.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
SEEDS = (0,) if a.quick else (0, 1, 2); STEPS = 500 if a.quick else 3000

def lognorm(C):
    C = C.toarray() if sp.issparse(C) else C
    return np.log1p(C / np.maximum(C.sum(1, keepdims=True), 1) * 1e4).astype(np.float32)

genes = np.load(D / "genes.npy"); meta = np.load(D / "test_meta.npz", allow_pickle=True)
Xte, Xtr = lognorm(sp.load_npz(D / "test_counts.npz")), lognorm(sp.load_npz(D / "train_counts.npz"))
Etr, Ete = np.load(D / "emb_train.npy"), np.load(D / "emb_test.npy")
mu, sd = Etr.mean(0), Etr.std(0) + 1e-6; Ztr, Zte = (Etr - mu) / sd, (Ete - mu) / sd
# groups for the within-group test: label x assay (cells in groups < 20 go to "label|other")
g = pd.Series(meta["y"].astype(str)) + "|" + pd.Series(meta["assay"].astype(str)); cnt = g.value_counts()
g = np.where(g.map(cnt) >= 20, g, pd.Series(meta["y"].astype(str)) + "|other")
Xres = residualize(Xte, g)

sets = {}
for line in open(D / "refs/hallmark.txt"):
    p = line.rstrip("\n").split("\t"); sets[p[0]] = {x for x in p[2:] if x}
G = set(genes); print("Hallmark genes in panel:", np.mean([len(s & G) / len(s) for s in sets.values()]).round(2))

units = {}   # name -> (list of test activation matrices, signed)
rng = np.random.default_rng(0)
pg = PCA(100, random_state=0).fit(Ztr); units["pca_geneformer"] = ([pg.transform(Zte)], True)
units["random_geneformer"] = ([Zte @ rng.normal(size=(Zte.shape[1], 512)) / 16], True)
pe = PCA(100, random_state=0).fit(Xtr); units["pca_expression"] = ([pe.transform(Xte)], True)
pe50 = PCA(50, random_state=0).fit(Xtr); P50tr, P50te = pe50.transform(Xtr), pe50.transform(Xte); m50, s50 = P50tr.mean(0), P50tr.std(0)
sae_gf, sae_ex, r2s = [], [], {"sae_geneformer": [], "sae_expression": []}
for s in SEEDS:
    m, r2 = train_sae(Ztr, 512, 8, STEPS, seed=s); sae_gf.append(encode(m, Zte)); r2s["sae_geneformer"].append(r2)
    m, r2 = train_sae((P50tr - m50) / s50, 512, 8, STEPS, seed=s); sae_ex.append(encode(m, (P50te - m50) / s50)); r2s["sae_expression"].append(r2)
units["sae_geneformer"] = (sae_gf, False); units["sae_expression"] = (sae_ex, False)
print("SAE train R2", {k: np.round(v, 3).tolist() for k, v in r2s.items()}, flush=True)

res = {"h1": {}, "r2": r2s}
profiles = {}
for name, (mats, signed) in units.items():
  for bias in ("none", "colz"):
    for mode in ("raw", "within_group"):
        rows = []
        for si, A in enumerate(mats):
            alive = (A != 0).sum(0) >= 20 if not signed else np.ones(A.shape[1], bool)
            Aw = residualize(A, g) if mode == "within_group" else A
            R = corr_matrix(Aw[:, alive], Xres if mode == "within_group" else Xte)
            profiles[(name, mode, si)] = R
            if bias == "colz": R = (R - R.mean(0)) / (R.std(0) + 1e-6)   # remove each gene's offset across units (well-measured genes correlate with everything)
            q, best = enrich_units(R, genes, sets, signed)
            rows.append({"n_units": int(alive.sum()), "dead_frac": float(1 - alive.mean()), "frac_enriched": float(np.mean(q < 0.05)),
                         "n_hallmarks": len({b for b, qq in zip(best, q) if qq < 0.05}), "median_neglog10q": float(np.median(-np.log10(np.clip(q, 1e-300, 1)))), "q": q.tolist()})
        res["h1"][f"{name}|{mode}|{bias}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "q"} | {"per_seed_frac": [r["frac_enriched"] for r in rows]}
        # bootstrap CI over units (pooled across seeds)
        allq = np.concatenate([np.array(r["q"]) for r in rows]); allq = allq[~np.isnan(allq)]; b = np.random.default_rng(0).choice(allq, (1000, len(allq)))
        res["h1"][f"{name}|{mode}|{bias}"]["frac_ci"] = [float(x) for x in np.percentile((b < 0.05).mean(1), [2.5, 97.5])]
        print(f"{name:20s} {mode:13s} {bias:5s} units {rows[0]['n_units']:4d} enriched {res['h1'][f'{name}|{mode}|{bias}']['frac_enriched']:.3f} {res['h1'][f'{name}|{mode}|{bias}']['frac_ci']} hallmarks {res['h1'][f'{name}|{mode}|{bias}']['n_hallmarks']:.1f}", flush=True)

# ---- GRN recovery against CollecTRI
ct = pd.read_csv(D / "refs/collectri.tsv", sep="\t"); ct = ct[["source_genesymbol", "target_genesymbol"]].drop_duplicates()
gi = {x: i for i, x in enumerate(genes)}; ct = ct[ct.source_genesymbol.isin(gi) & ct.target_genesymbol.isin(gi)]
cnt = ct.groupby("source_genesymbol").size(); tfs = sorted(cnt[cnt >= 8].index); tf_idx = np.array([gi[t] for t in tfs])
ct = ct[ct.source_genesymbol.isin(tfs)]; tg_all = sorted(set(ct.target_genesymbol) - set(tfs) | set(ct.target_genesymbol))
r = np.random.default_rng(0); tgs = sorted(r.choice(tg_all, min(600, len(tg_all)), replace=False)); tg_idx = np.array([gi[t] for t in tgs])
edges = set(zip(ct.source_genesymbol, ct.target_genesymbol))
L = np.array([[(t, g_) in edges for t in tfs] for g_ in tgs]); self_ = np.array([[t == g_ for t in tfs] for g_ in tgs])
print(f"{len(tfs)} TFs, {len(tgs)} targets, prevalence {L.mean():.4f}", flush=True)
def fix(S): S = S.copy(); S[self_] = S.min(); return S
def genie(X, ntrees=60):
    sub = np.random.default_rng(0).choice(len(X), 3000, replace=False); Xs = X[sub]
    def one(j):
        cols = [k for k, t in enumerate(tf_idx) if t != j]
        m = ExtraTreesRegressor(ntrees, max_features=0.3, min_samples_leaf=5, n_jobs=1, random_state=0).fit(Xs[:, tf_idx[cols]], Xs[:, j])
        row = np.zeros(len(tf_idx)); row[cols] = m.feature_importances_; return row
    return np.stack(Parallel(n_jobs=-1)(delayed(one)(j) for j in tg_idx))
res["grn"] = {"n_tfs": len(tfs), "n_targets": len(tgs), "prevalence": float(L.mean())}
def rec(name, S): res["grn"][name] = dict(zip(("auprc", "lo", "hi"), boot_auprc(fix(S), L))); print(f"{name:34s} {res['grn'][name]['auprc']:.4f} [{res['grn'][name]['lo']:.4f}, {res['grn'][name]['hi']:.4f}]", flush=True)
rec("coexpression", pearson_scores(Xte, tf_idx, tg_idx)); rec("coexpression_within_group", pearson_scores(Xres, tf_idx, tg_idx))
rec("genie3_lite", genie(Xte)); rec("genie3_lite_within_group", genie(Xres))
for name in units:
    for mode in ("raw", "within_group"):
        for si in range(len(units[name][0])):
            R = profiles[(name, mode, si)]
            rec(f"{name}|{mode}|seed{si}", cosine_scores(R, tf_idx, tg_idx))
res["grn"]["random_expected"] = float(L.mean())
json.dump(res, open(out / ("quick.json" if a.quick else "e23.json"), "w"), indent=1)
