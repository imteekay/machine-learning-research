"""Figure + exploratory check: is prediction norm only a proxy for true effect size? Run with matplotlib available."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]; res = root / "results" / "confirmatory"
df = pd.read_csv(res / "per_run.csv"); g = df.groupby(["line", "pert"]).mean(numeric_only=True).reset_index()
lines = ["K562", "RPE1", "HepG2", "Jurkat"]; S = json.load(open(res / "summary.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
models = [("donor_shuf", "shuffled donors"), ("donor", "donor average"), ("op_diag", "operator, diagonal"), ("op_rank", "operator, rank 128")]
w = 0.2
for j, (m, lab) in enumerate(models):
    ax[0].bar(np.arange(4) + j * w, [S["per_line"][L][m]["cen"] for L in lines], w, label=lab)
ax[0].set_xticks(np.arange(4) + 1.5 * w); ax[0].set_xticklabels(lines); ax[0].set_ylabel("median centered Pearson Δ (held-out line)"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("Transport to a held-out line (mean baseline = 0)")
fr = np.linspace(0.1, 1, 10)
for L in lines:
    d = g[g.line == L]; o = np.argsort(-d.norm_op.values); a = d.op_rank_cen.values[o]
    ax[1].plot(fr, [a[: max(1, int(round(f * len(a))))].mean() for f in fr], label=L)
ax[1].set_xlabel("fraction of queries answered (ranked by prediction norm)"); ax[1].set_ylabel("mean centered Pearson Δ"); ax[1].set_title("Selective prediction"); ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(res / "e48.png", dpi=140)
# exploratory: within effect-size tertiles, does norm still rank accuracy?
out = {}
for L in lines:
    d = g[g.line == L].copy(); d["t"] = pd.qcut(d.strength, 3, labels=False)
    out[L] = {"spearman_norm_vs_strength": float(stats.spearmanr(d.norm_op, d.strength).statistic),
              "within_tertile_spearman": [float(stats.spearmanr(x.norm_op, x.op_rank_cen).statistic) for _, x in d.groupby("t")],
              "strength_vs_acc_spearman": float(stats.spearmanr(d.strength, d.op_rank_cen).statistic)}
    # partial: residualise both on rank of strength
    rs = stats.rankdata(d.strength)
    def resid(v):
        r = stats.rankdata(v); b = np.polyfit(rs, r, 1); return r - np.polyval(b, rs)
    out[L]["partial_spearman_given_strength"] = float(np.corrcoef(resid(d.norm_op.values), resid(d.op_rank_cen.values))[0, 1])
json.dump(out, open(res / "exploratory_norm_vs_strength.json", "w"), indent=1); print(json.dumps(out, indent=1))
