"""E4.2: where does the ATAC gain concentrate? Stratifies the per-pair gain (RNA+ATAC vs RNA) from E4.1 by TF class and cell type."""
import json
from pathlib import Path

import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

root = Path(__file__).resolve().parents[1]
df = pd.concat([pd.read_parquet(root / f"results/per_pair_seed{s}.parquet").assign(seed=s) for s in (0, 1, 2)])
# TF classes by biology (fixed before looking at the gains)
CLASS = {**{t: "erythroid_core" for t in "GATA1 KLF1 TAL1 GFI1B LDB1 LMO2 NFE2".split()},
         **{t: "progenitor_regulator" for t in "GATA2 RUNX1 MYB BCL11A PRDM16 SOX12".split()},
         **{t: "myeloid_stress_signaling" for t in "SPI1 IRF1 IRF9 FOSL1 ATF4 SNAI2".split()}}
res = {}
for split in ("unseen_tf", "unseen_ctx"):
    d = df[(df.split == split) & df.model.isin(["ridge_rna", "ridge_rna_atac"]) & (df.seed == 0)]
    k = ["tf", "ctx", "celltype"]
    w = d.pivot_table(index=k, columns="model", values=["pearson_centered", "mae", "pearson_top50"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["gain_centered"] = w.pearson_centered_ridge_rna_atac - w.pearson_centered_ridge_rna
    w["gain_mae"] = w.mae_ridge_rna - w.mae_ridge_rna_atac                       # positive = ATAC helps
    w["tf_class"] = w.tf.map(CLASS)
    r = {"overall_gain_centered": float(w.gain_centered.mean()), "overall_gain_mae": float(w.gain_mae.mean())}
    for by in ("tf_class", "celltype"):
        g = w.groupby(by)[["gain_centered", "gain_mae"]].agg(["mean", "count"])
        r[by] = {str(i): {"gain_centered": float(g.loc[i, ("gain_centered", "mean")]), "gain_mae": float(g.loc[i, ("gain_mae", "mean")]), "n": int(g.loc[i, ("gain_centered", "count")])} for i in g.index}
        groups = [x.gain_centered.values for _, x in w.groupby(by) if len(x) > 2]
        r[by]["kruskal_p"] = float(stats.kruskal(*groups).pvalue) if len(groups) > 1 else None
    # interaction test: does the gain depend on class? mixed model with a random intercept per TF; LR test vs intercept-only
    for target in ("gain_centered", "gain_mae"):
        try:
            full = smf.mixedlm(f"{target} ~ C(tf_class)", w, groups=w["tf"]).fit(reml=False)
            null = smf.mixedlm(f"{target} ~ 1", w, groups=w["tf"]).fit(reml=False)
            lr = 2 * (full.llf - null.llf); r[f"mixed_LR_p_class_{target}"] = float(stats.chi2.sf(lr, 2))
        except Exception as e:  # singular fits on tiny groups
            r[f"mixed_LR_p_class_{target}"] = f"failed: {type(e).__name__}"
    # does the gain track how much chromatin differs between the held-out context and the training contexts? (unseen_ctx)
    res[split] = r
    print(split, json.dumps(r, indent=1))
json.dump(res, open(root / "results/e42.json", "w"), indent=1)
