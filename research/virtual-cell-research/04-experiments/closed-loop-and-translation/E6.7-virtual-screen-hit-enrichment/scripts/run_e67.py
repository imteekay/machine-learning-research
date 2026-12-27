"""E6.7: hit enrichment of virtual screens on held-out Tahoe drugs, drug split vs MoA split (reuses E4.7 data and code)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path(__file__).resolve().parents[1]; e47 = root.parents[1] / "perturbation-and-causality" / "E4.7-mean-shift-split-ladder"
sys.path.insert(0, str(root / "src")); sys.path.insert(0, str(e47 / "src"))
from meanshift_ladder import make_deltas, morgan_embedding, make_split, build_priors, features, fit_ridge, predict_ridge
from hit_enrichment import (PROGRAM, program_columns, program_score, hit_threshold, screen_precision, hit_rate_curve, enrichment, morgan_bits, tanimoto_knn_scores)

res = root / "results"; res.mkdir(exist_ok=True)
SEEDS = (0, 1, 2); K = 20; KS = list(range(1, 51)); MIN_DRUGS = 20
z = np.load(e47 / "data" / "pseudobulk.npz", allow_pickle=True); X, genes = z["X"], z["genes"]
units = pd.read_parquet(e47 / "data" / "units.parquet"); dm = pd.read_parquet(e47 / "data" / "drugs.parquet").drop_duplicates("drug").set_index("drug")
Y, meta, ctrl = make_deltas(X, units); drugs = sorted(meta.drug.unique()); lines = sorted(ctrl)
cols = program_columns(genes); print("program genes in panel:", [genes[i] for i in cols], flush=True)
Dm, ok = morgan_embedding([dm.canonical_smiles.get(d) for d in drugs]); d_index = {d: i for i, d in enumerate(drugs)}; c_index = {c: i for i, c in enumerate(lines)}
C = np.array([ctrl[c] for c in lines]); C = C - C.mean(0); U, S, _ = np.linalg.svd(C, full_matrices=False); Ce = (U[:, :16] * S[:16]).astype(np.float32)
F = features(Dm, Ce, meta, d_index, c_index); bits = morgan_bits([dm.canonical_smiles.get(d) for d in drugs]); moa_of = dm["moa-fine"].to_dict()
truth_score = program_score(Y, cols)
rows, curves, thr_log = [], [], []
for regime in ("drug", "moa"):
    for seed in SEEDS:
        te = make_split(regime, meta, moa_of, seed); tr = ~te
        thr = hit_threshold(truth_score[tr]); hit = truth_score >= thr; thr_log.append(dict(regime=regime, seed=seed, threshold=thr, train_hit_rate=float(hit[tr].mean()), test_hit_rate=float(hit[te].mean())))
        P = build_priors(Y, meta, tr, "drug"); grp = meta.drug.values
        m_res = fit_ridge(F[tr], (Y - P)[tr], grp[tr], seed=seed); m_dir = fit_ridge(F[tr], Y[tr], grp[tr], seed=seed)
        pred = {"prior_line_mean": program_score(P, cols), "ridge_resid": program_score(P + predict_ridge(m_res, F), cols), "ridge_direct": program_score(predict_ridge(m_dir, F), cols)}
        # Tanimoto kNN: training drug score = mean program score over its training lines
        trd = meta[tr].assign(s=truth_score[tr]).groupby("drug").s.mean(); trd_idx = np.array([d_index[d] for d in trd.index]); ted = sorted(meta[te].drug.unique()); ted_idx = np.array([d_index[d] for d in ted])
        knn = dict(zip(ted, tanimoto_knn_scores(bits[ted_idx], bits[trd_idx], trd.values)))
        pred["tanimoto_knn5"] = np.array([knn.get(d, np.nan) for d in meta.drug])
        # diagnostic ceiling (NOT a valid predictor): the held-out drug's own measured score in the other lines
        tes = pd.Series(np.where(te, truth_score, 0.0)); gsum = tes.groupby(meta.drug.values).transform("sum").values; gn = pd.Series(te.astype(float)).groupby(meta.drug.values).transform("sum").values
        pred["oracle_other_lines"] = np.where(te & (gn > 1), (gsum - truth_score) / np.maximum(gn - 1, 1), np.nan)
        rng = np.random.default_rng(seed)
        for c in lines:
            m = te & (meta.cell_line.values == c)
            if m.sum() < MIN_DRUGS: continue
            h = hit[m]
            for name, p in list(pred.items()) + [("random", rng.random(len(meta)))]:
                r = screen_precision(p[m], h, K, rng)
                if r is None: continue
                rows.append(dict(regime=regime, seed=seed, line=c, model=name, precision=r[0], base=r[1], n=int(m.sum())))
                curves.append(dict(regime=regime, seed=seed, line=c, model=name, **{f"k{k}": v for k, v in zip(KS, hit_rate_curve(p[m], h, KS, rng))}))
        print(regime, seed, "test drugs", meta.drug[te].nunique(), "thr", round(thr, 4), "test hit rate", round(float(hit[te].mean()), 3), flush=True)
R = pd.DataFrame(rows); R.to_parquet(res / "screens.parquet"); Cv = pd.DataFrame(curves); Cv.to_parquet(res / "curves.parquet")
out = {"program_genes": [str(genes[i]) for i in cols], "thresholds": thr_log, "enrichment_at_20": {}}
for regime in ("drug", "moa"):
    out["enrichment_at_20"][regime] = {}
    for model in R.model.unique():
        s = R[(R.regime == regime) & (R.model == model)]; e, lo, hi = enrichment(s.precision.values, s.base.values)
        out["enrichment_at_20"][regime][model] = dict(enrichment=e, lo=lo, hi=hi, mean_precision=float(s.precision.mean()), mean_base=float(s.base.mean()), n_screens=len(s))
d, m = out["enrichment_at_20"]["drug"]["ridge_resid"], out["enrichment_at_20"]["moa"]["ridge_resid"]
out["decision"] = dict(drug_split_ge_2x=bool(d["enrichment"] >= 2.0), moa_split_ge_1_5x=bool(m["enrichment"] >= 1.5), moa_split_le_1_2x=bool(m["enrichment"] <= 1.2),
                       H_supported=bool(d["enrichment"] >= 2.0 and m["enrichment"] >= 1.5), null_met=bool(m["enrichment"] <= 1.2))
(res / "e67.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["decision"]))
for regime in ("drug", "moa"):
    print(regime, {k: (round(v["enrichment"], 2), round(v["lo"], 2), round(v["hi"], 2), round(v["mean_precision"], 3), round(v["mean_base"], 3)) for k, v in out["enrichment_at_20"][regime].items()})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a, regime in zip(ax, ("drug", "moa")):
    for model in ("random", "prior_line_mean", "ridge_resid", "tanimoto_knn5", "oracle_other_lines"):
        cc = Cv[(Cv.regime == regime) & (Cv.model == model)]; a.plot(KS, cc[[f"k{k}" for k in KS]].mean().values, label=model)
    a.set_title(f"{regime} split: hit rate in top k", fontsize=9); a.set_xlabel("k")
ax[0].set_ylabel("hit rate"); ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(res / "e67_hit_rate_curves.png", dpi=130)
