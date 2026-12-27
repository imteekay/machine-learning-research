"""E4.8 confirmatory run: leave-one-line-out transport over K562, RPE1, HepG2, Jurkat. `--quick` = pilot (1 repeat, subsampled)."""
import argparse, json, sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd
from scipy import stats
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from zo1_mini.core import (donor_average, fit_operator, centered_scores, pred_norm, donor_agreement, selective_gain, bootstrap_ci)
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results" / ("pilot" if a.quick else "confirmatory"); out.mkdir(parents=True, exist_ok=True)
E44 = root.parents[1] / "perturbation-and-causality" / "E4.4-target-or-shortcut" / "data"

def load_bulk(path):
    A = ad.read_h5ad(path); o = A.obs.copy(); o["gene"] = [i.split("_")[1] for i in o.index]
    X = np.asarray(A.X, dtype=np.float32); X[~np.isfinite(X)] = 0
    names = A.var.gene_name.values
    ok = (~o.gene.str.contains("non-targeting")) & (o.num_cells_filtered >= 25)
    df = pd.DataFrame(X[ok.values]); df["gene"] = o.gene[ok].values
    D = df.groupby("gene").mean()
    return D.values.astype(np.float32), D.index.values, names

def load_npz(path):
    d = np.load(path, allow_pickle=True); return d["D"], d["pert"], d["genes"]

raw = {"K562": load_bulk(E44 / "k562_gwps_bulk.h5ad"), "RPE1": load_bulk(E44 / "rpe1_bulk.h5ad"),
       "HepG2": load_npz(root / "data/hepg2_pseudobulk.npz"), "Jurkat": load_npz(root / "data/jurkat_pseudobulk.npz")}
for k, (D, p, g) in raw.items(): print(k, D.shape, flush=True)
# gene intersection, then 2,000 highest mean response variance across lines (no perturbation labels used)
genes = None
for D, p, g in raw.values(): genes = set(g) if genes is None else genes & set(g)
genes = np.array(sorted(genes))
def to_genes(D, g):
    idx = {n: i for i, n in enumerate(g)}; seen = {}
    for n in genes: seen[n] = idx[n]  # first occurrence mapping below handles duplicates
    first = {}
    for i, n in enumerate(g): first.setdefault(n, i)
    return D[:, [first[n] for n in genes]]
M = {k: to_genes(D, g) for k, (D, p, g) in raw.items()}
var = np.mean([np.var(m, 0) for m in M.values()], 0)
keep = np.argsort(-var)[:2000]; gsel = genes[keep]
M = {k: m[:, keep] for k, m in M.items()}
P = {k: raw[k][1] for k in raw}
common = sorted(set.intersection(*[set(p) for p in P.values()]))
print("common genes", len(genes), "-> 2000; perturbations in all four lines:", len(common), flush=True)
rowix = {k: {p: i for i, p in enumerate(P[k])} for k in P}
Z = {k: np.stack([M[k][rowix[k][p]] for p in common]) for k in M}
gcol = {g: i for i, g in enumerate(gsel)}
selfc = np.array([gcol.get(p, -1) for p in common])
n_all = len(common)
if a.quick: sub = np.random.default_rng(0).choice(n_all, 400, replace=False); Z = {k: v[sub] for k, v in Z.items()}; selfc = selfc[sub]; common = [common[i] for i in sub]; n_all = 400
reps = 1 if a.quick else 3
rows = []
lines = list(Z)
for L in lines:
    donors = np.stack([Z[d] for d in lines if d != L]); Y = Z[L]; X = donor_average(donors)
    agree = donor_agreement(donors)
    for rep in range(reps):
        rng = np.random.default_rng(rep); perm = rng.permutation(n_all)
        folds = np.array_split(rng.permutation(n_all), 5)
        for f, te in enumerate(folds):
            tr = np.setdiff1d(np.arange(n_all), te); mu = Y[tr].mean(0)
            Xs = X[perm]                                  # shuffled donors (negative control)
            preds = {"mean": np.tile(mu, (len(te), 1)), "donor": X[te], "donor_shuf": Xs[te]}
            s = float((X[tr] * Y[tr]).sum() / (X[tr] ** 2).sum()); preds["donor_scaled"] = (X[te] - X[tr].mean(0)) * s + X[tr].mean(0)   # exploratory
            preds["op_diag"] = fit_operator(X[tr], Y[tr], rank=0)(X[te])
            preds["op_rank"] = fit_operator(X[tr], Y[tr], rank=128)(X[te])
            preds["op_rank_shuf"] = fit_operator(Xs[tr], Y[tr], rank=128)(Xs[te])
            res = {m: centered_scores(p, Y[te], mu, selfc[te]) for m, p in preds.items()}
            nr = {m: pred_norm(preds[m], mu, selfc[te]) for m in ["donor", "op_rank"]}
            strength = np.linalg.norm(Y[te] - mu, axis=1)
            for j, i in enumerate(te):
                r = {"line": L, "rep": rep, "fold": f, "pert": common[i], "strength": strength[j], "agree": agree[i],
                     "norm_donor": nr["donor"][j], "norm_op": nr["op_rank"][j]}
                for m in res: r[f"{m}_cen"], r[f"{m}_top"], r[f"{m}_raw"] = res[m][0][j], res[m][1][j], res[m][2][j]
                rows.append(r)
            print(L, rep, f, {m: round(float(np.median(res[m][0])), 3) for m in res}, flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "per_run.csv", index=False)
g = df.groupby(["line", "pert"]).mean(numeric_only=True).reset_index()   # average repeats per (line, perturbation)
S = {"n_perturbations_all_four_lines": n_all, "n_genes": 2000, "per_line": {}}
H1, H2 = [], []
rng = np.random.default_rng(0)
for L in lines:
    d = g[g.line == L]; s = {}
    for m in ["mean", "donor", "donor_shuf", "donor_scaled", "op_diag", "op_rank", "op_rank_shuf"]:
        s[m] = {k: float(d[f"{m}_{k}"].median()) for k in ["cen", "top", "raw"]}
    diff = d.donor_cen - d.mean_cen; lo, hi = bootstrap_ci(diff)
    s["donor_minus_mean_cen"] = {"mean": float(diff.mean()), "ci95": [lo, hi]}
    s["donor_minus_shuf_cen"] = float((d.donor_cen - d.donor_shuf_cen).median())
    h1 = bool(lo > 0 and s["donor_minus_shuf_cen"] >= 0.05); H1.append(h1)
    s["op_minus_donor_cen"] = float((d.op_rank_cen - d.donor_cen).median()); s["opshuf_minus_donor_cen"] = float((d.op_rank_shuf_cen - d.donor_cen).median())
    h2 = bool(s["op_minus_donor_cen"] >= 0.03 and (s["op_minus_donor_cen"] - s["opshuf_minus_donor_cen"]) >= 0.03); H2.append(h2)
    s["H1"], s["H2"] = h1, h2
    # reliability (operator predictions and plain donor average)
    for name, sc, acc in [("op_norm", d.norm_op.values, d.op_rank_cen.values), ("donor_norm", d.norm_donor.values, d.donor_cen.values),
                          ("donor_agreement", d.agree.values, d.donor_cen.values)]:
        s[name] = {"spearman": float(stats.spearmanr(sc, acc).statistic), "top_half_gain": selective_gain(sc, acc)}
    s["random_top_half_gain"] = float(np.mean([selective_gain(rng.normal(size=len(d)), d.op_rank_cen.values) for _ in range(200)]))
    hi_ = d.strength >= d.strength.median()
    s["by_effect_size"] = {"high": {m: float(d[hi_][f"{m}_cen"].median()) for m in ["donor", "op_rank"]}, "low": {m: float(d[~hi_][f"{m}_cen"].median()) for m in ["donor", "op_rank"]}}
    S["per_line"][L] = s
pooled_sp = float(stats.spearmanr(g.norm_op, g.op_rank_cen).statistic)
# pooled top-half gain: within-line top half (scores are not comparable across lines)
gain = float(np.mean([selective_gain(g[g.line == L].norm_op.values, g[g.line == L].op_rank_cen.values) for L in lines]))
S["H1_all_lines"], S["H2_at_least_3_of_4"] = bool(all(H1)), bool(sum(H2) >= 3)
S["H3"] = {"pooled_spearman_op_norm": pooled_sp, "mean_within_line_top_half_gain": gain,
           "holds": bool(pooled_sp >= 0.4 and gain >= 0.05 and gain - np.mean([S["per_line"][L]["random_top_half_gain"] for L in lines]) >= 0.05)}
json.dump(S, open(out / "summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != "per_line"}, indent=1))
for L in lines: print(L, {m: round(S["per_line"][L][m]["cen"], 3) for m in ["mean", "donor", "donor_shuf", "op_diag", "op_rank", "op_rank_shuf"]}, "H1", S["per_line"][L]["H1"], "H2", S["per_line"][L]["H2"])
