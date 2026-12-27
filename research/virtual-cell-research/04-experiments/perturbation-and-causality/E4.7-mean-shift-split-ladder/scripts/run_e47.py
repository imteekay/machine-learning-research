"""E4.7: gain of a ridge-on-residual model over the mean-shift prior along the split ladder (pair > drug > MoA > cell line)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from meanshift_ladder import (make_deltas, morgan_embedding, make_split, build_priors, features, fit_ridge, predict_ridge,
                              pearson_rows, gene_sets, systema_center, boot_ci, RUNGS)

root = Path(__file__).resolve().parents[1]; data, res = root / "data", root / "results"; res.mkdir(exist_ok=True)
SEEDS = (0, 1, 2); NB = 1000
WIDE = "--wide" in sys.argv; ALPHAS = (1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8) if WIDE else (1, 10, 100, 1e3, 1e4, 1e5); TAG = "_wide" if WIDE else ""
z = np.load(data / "pseudobulk.npz", allow_pickle=True); X = z["X"]; genes = z["genes"]
units = pd.read_parquet(data / "units.parquet"); dm = pd.read_parquet(data / "drugs.parquet").drop_duplicates("drug").set_index("drug")
Y, meta, ctrl = make_deltas(X, units)
drugs = sorted(meta.drug.unique()); lines = sorted(ctrl)
meta = meta[meta.drug.isin(dm.index)].reset_index(drop=True) if False else meta
Dm, ok = morgan_embedding([dm.canonical_smiles.get(d) for d in drugs]); d_index = {d: i for i, d in enumerate(drugs)}
C = np.array([ctrl[c] for c in lines]); C = C - C.mean(0); U, S, _ = np.linalg.svd(C, full_matrices=False); Ce = (U[:, :16] * S[:16]).astype(np.float32)
c_index = {c: i for i, c in enumerate(lines)}; F = features(Dm, Ce, meta, d_index, c_index)
moa_of = dm["moa-fine"].to_dict()
print(f"rows {len(meta)} drugs {meta.drug.nunique()} lines {meta.cell_line.nunique()} median cells/unit {int(meta.n_cells.median())} genes {Y.shape[1]} smiles_ok {int(ok.sum())}/{len(ok)}", flush=True)
rows = []
for rung in RUNGS:
    for seed in SEEDS:
        te = make_split(rung, meta, moa_of, seed); tr = ~te
        if rung == "pair":  # drop test pairs whose drug has no training line
            pass
        P = build_priors(Y, meta, tr, rung); R = Y - P
        grp = {"pair": np.arange(len(meta)), "drug": meta.drug.values, "moa": meta.drug.values, "cell": meta.cell_line.values}[rung]
        m_res = fit_ridge(F[tr], R[tr], grp[tr], alphas=ALPHAS, seed=seed); m_dir = fit_ridge(F[tr], Y[tr], grp[tr], alphas=ALPHAS, seed=seed)
        pred = {"prior": P[te], "ridge_resid": P[te] + predict_ridge(m_res, F[te]), "ridge_direct": predict_ridge(m_dir, F[te])}
        top = gene_sets(Y, tr, 50); cen = systema_center(Y, meta, tr, rung)[te]; truth = Y[te]
        for name, p in pred.items():
            rows.append(pd.DataFrame(dict(rung=rung, seed=seed, model=name, drug=meta.drug.values[te], cell_line=meta.cell_line.values[te],
                pearson_top50=pearson_rows(p, truth, top), pearson_all=pearson_rows(p, truth),
                pearson_top50_systema=pearson_rows(p - cen, truth - cen, top), mse_top50=((p[:, top] - truth[:, top]) ** 2).mean(1))))
        rows.append(pd.DataFrame(dict(rung=rung, seed=seed, model="control", drug=meta.drug.values[te], cell_line=meta.cell_line.values[te],
                pearson_top50=0.0, pearson_all=0.0, pearson_top50_systema=pearson_rows(-cen, truth - cen, top), mse_top50=(truth[:, top] ** 2).mean(1))))
        print(rung, seed, "test rows", int(te.sum()), "test drugs", meta.drug[te].nunique(), "alpha", m_res["alpha"], "ridge_direct alpha", m_dir["alpha"], flush=True)
R = pd.concat(rows, ignore_index=True); R.to_parquet(res / f"row_metrics{TAG}.parquet")
out = {"n_rows": len(meta), "n_drugs": int(meta.drug.nunique()), "n_lines": int(meta.cell_line.nunique()), "median_cells_per_unit": int(meta.n_cells.median()), "rungs": {}}
for rung in RUNGS:
    out["rungs"][rung] = {}
    for metric in ("pearson_top50", "pearson_top50_systema", "pearson_all", "mse_top50"):
        pv = R[R.rung == rung].groupby(["model", "drug", "seed"])[metric].mean().groupby(["model", "drug"]).mean().unstack(0)  # drug x model
        e = {}
        for mdl in pv.columns: m, lo, hi, _ = boot_ci(pv[mdl].values, NB); e[mdl] = dict(mean=m, lo=lo, hi=hi)
        g = (pv["ridge_resid"] - pv["prior"]); m, lo, hi, b = boot_ci(g.values, NB); e["gain_ridge_resid_minus_prior"] = dict(mean=m, lo=lo, hi=hi, n_drugs=len(g))
        gd = (pv["ridge_direct"] - pv["prior"]); m, lo, hi, _ = boot_ci(gd.values, NB); e["gain_ridge_direct_minus_prior"] = dict(mean=m, lo=lo, hi=hi)
        out["rungs"][rung][metric] = e
# decision rules (fixed in README before the run)
g = {r: out["rungs"][r]["pearson_top50"]["gain_ridge_resid_minus_prior"] for r in RUNGS}
order_ok = g["pair"]["mean"] > g["drug"]["mean"] > g["moa"]["mean"] > g["cell"]["mean"]
def bootdiff(a, b):
    pa = R[R.rung == a].groupby(["model", "drug", "seed"]).pearson_top50.mean().groupby(["model", "drug"]).mean().unstack(0); pb = R[R.rung == b].groupby(["model", "drug", "seed"]).pearson_top50.mean().groupby(["model", "drug"]).mean().unstack(0)
    ga, gb = (pa.ridge_resid - pa.prior).values, (pb.ridge_resid - pb.prior).values; rng = np.random.default_rng(0)
    d = np.array([ga[rng.integers(0, len(ga), len(ga))].mean() - gb[rng.integers(0, len(gb), len(gb))].mean() for _ in range(NB)])
    return float(ga.mean() - gb.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
dm_, lo, hi = bootdiff("pair", "cell"); sys_cell = out["rungs"]["cell"]["pearson_top50_systema"]["gain_ridge_resid_minus_prior"]
out["decision"] = dict(order_pair_gt_drug_gt_moa_gt_cell=bool(order_ok), pair_minus_cell=dict(mean=dm_, lo=lo, hi=hi), first_last_outside_ci=bool(lo > 0 or hi < 0),
                       systema_cell_gain=sys_cell, systema_cell_ci_contains_zero=bool(sys_cell["lo"] <= 0 <= sys_cell["hi"]))
out["decision"]["H_supported"] = bool(order_ok and (lo > 0 or hi < 0) and out["decision"]["systema_cell_ci_contains_zero"])
(res / f"e47{TAG}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["decision"], indent=1))
for r in RUNGS:
    e = out["rungs"][r]["pearson_top50"]; print(r, {k: round(v["mean"], 3) for k, v in e.items()})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for a, met, ttl in zip(ax, ("pearson_top50", "pearson_top50_systema"), ("Pearson delta, top-50 variable genes", "Systema-style residual Pearson")):
    gg = [out["rungs"][r][met]["gain_ridge_resid_minus_prior"] for r in RUNGS]
    a.errorbar(range(4), [x["mean"] for x in gg], yerr=[[x["mean"] - x["lo"] for x in gg], [x["hi"] - x["mean"] for x in gg]], fmt="o-", capsize=3)
    a.axhline(0, c="k", lw=.8); a.set_xticks(range(4)); a.set_xticklabels(RUNGS); a.set_title(ttl, fontsize=9); a.set_ylabel("ridge-resid minus mean-shift")
fig.tight_layout(); fig.savefig(res / f"e47_ladder{TAG}.png", dpi=130)
