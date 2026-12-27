"""Make the SYNTHETIC gallery: one figure per data type + a shape/scale table. Run: uv run python -I scripts/make_gallery.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_gallery.generators as g

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)
C = {"healthy": "#0072B2", "tf=1%": "#E69F00", "tf=5%": "#D55E00", "tf=20%": "#CC79A7"}
TFS = {"healthy": 0.0, "tf=1%": 0.01, "tf=5%": 0.05, "tf=20%": 0.20}
rng = lambda s: np.random.default_rng(s)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def save(fig, name, title):
    fig.suptitle(f"SYNTHETIC: {title}", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / f"SYNTHETIC_{name}.png", dpi=130)
    plt.close(fig)


N = 300
tf_of = lambda v: np.full(N, v)

# 1. fragment lengths -------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ratios = {}
for k, v in TFS.items():
    c = g.fragment_hist(N, tf_of(v), rng(1), depth=np.ones(N))
    ax[0].plot(g.FRAG_LEN, (c / c.sum(1, keepdims=True)).mean(0), color=C[k], label=k)
    ax[1].plot(g.FRAG_LEN, (c / c.sum(1, keepdims=True)).mean(0), color=C[k])
    ratios[k] = g.short_long_ratio(c)
ax[0].set(title="Fragment-length density (mean of 300)", xlabel="length (bp)", ylabel="fraction of fragments")
ax[0].legend(frameon=False)
ax[1].set(xlim=(100, 200), title="Zoom: 167 bp peak, ~10 bp ripple, shift left", xlabel="length (bp)")
ax[2].boxplot(list(ratios.values()), tick_labels=list(ratios), showfliers=False)
ax[2].set(title="Short/long ratio per sample", ylabel="(100-150) / (151-220)")
save(fig, "fragment_lengths", "fragment-length histograms (351 bins per sample; counts sum to depth)")

# 2. end motifs -------------------------------------------------------------
h = g.end_motifs(N, tf_of(0), rng(2)); t = g.end_motifs(N, tf_of(0.05), rng(2))
fh, ft = h / h.sum(1, keepdims=True), t / t.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
order = np.argsort(-fh.mean(0))
ax[0].bar(range(20), fh.mean(0)[order][:20], color=C["healthy"])
ax[0].set_xticks(range(20), [g.MOTIFS[i] for i in order[:20]], rotation=90, fontsize=7)
ax[0].set(title="Top 20 healthy end motifs", ylabel="mean frequency")
lfc = np.log2(ft.mean(0) / fh.mean(0))
ax[1].scatter(fh.mean(0), lfc, s=8, color=C["tf=5%"])
ax[1].axhline(0, color="gray", lw=.5); ax[1].set_xscale("log")
ax[1].set(title="Tumor (5%) vs healthy per motif", xlabel="healthy frequency", ylabel="log2 fold change")
ax[2].hist(h.sum(1), bins=30, color=C["healthy"])
ax[2].set(title="Per-sample total counts (depth varies)", xlabel="end-motif reads")
save(fig, "end_motifs", "end-motif 4-mers (256 features, compositional: frequencies sum to 1)")

# 3. bin coverage / CNV -----------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
for a, (k, v) in zip(ax, [("healthy", 0.0), ("tf=20%", 0.2)]):
    _, lr = g.bin_coverage(1, np.array([v]), rng(3), reads=5e6)
    a.scatter(range(g.N_BINS), lr[0], s=4, color=C[k]); a.axhline(0, color="gray", lw=.5)
    a.set(ylabel="log2 ratio", title=k, ylim=(-1, 1))
ax[1].set_xlabel("genomic bin (~5 Mb each); arm-level gains/losses appear only with tumor DNA")
save(fig, "bin_coverage_cnv", "per-bin coverage, log2 ratio (500 bins; tumor effect is tiny below ~5%)")

# 4. methylation ------------------------------------------------------------
beta, f = g.methylation_beta(N, tf_of(0.05), rng(4))
cnt = g.methylation_counts(N, tf_of(0), rng(5), depth=np.exp(rng(6).normal(0, .6, N)))
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
ax[0].hist(beta.ravel(), bins=40, color=C["healthy"]); ax[0].set(title="Beta values (array/WGBS): bimodal", xlabel="beta")
ax[1].hist(cnt.ravel(), bins=np.arange(0, 20), color=C["tf=1%"]); ax[1].set(title="cfMeDIP region counts: zeros + low counts", xlabel="reads per region")
ax[2].scatter(cnt.sum(1), (cnt == 0).mean(1), s=8, color=C["tf=5%"]); ax[2].set(title="Depth drives sparsity", xlabel="library size", ylabel="fraction of zero regions")
idx = np.argsort(f[:, -1])[:40]
ax[3].bar(range(40), f[idx, :6].sum(1), color=C["healthy"], label="blood cells (6)")
ax[3].bar(range(40), f[idx, 6:-1].sum(1), bottom=f[idx, :6].sum(1), color="#999999", label="other tissue")
ax[3].bar(range(40), f[idx, -1], bottom=1 - f[idx, -1], color=C["tf=5%"], label="tumor"); ax[3].legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
ax[3].set(title="True cell-type mixture of 40 samples", xlabel="sample", ylim=(0, 1.2))
save(fig, "methylation", "methylation: counts (cfMeDIP) vs beta (array/WGBS) and the cell-type mixture behind them")

# 5. cfRNA and protein ------------------------------------------------------
rna = g.cfrna_counts(N, tf_of(0), rng(7)); npx, m = g.protein_npx(N, tf_of(0), rng(8))
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
mu, var = rna.mean(0), rna.var(0)
ax[0].loglog(mu + 1e-2, var + 1e-2, ".", ms=3, color=C["healthy"]); ax[0].plot([.01, 1e3], [.01, 1e3], "k--", lw=.7)
ax[0].set(title="cfRNA: variance >> mean (not Poisson)", xlabel="mean", ylabel="variance")
ax[1].hist(rna.sum(1), bins=30, color=C["tf=1%"]); ax[1].set(title="cfRNA library sizes (low input)", xlabel="total counts")
ax[2].hist(npx.ravel(), bins=50, color=C["tf=5%"]); ax[2].set(title="Protein NPX (log2 scale)", xlabel="NPX")
ax[3].hist(m.mean(0), bins=30, color="#999999"); ax[3].set(title="Fraction below LOD per protein", xlabel="fraction censored")
save(fig, "rna_protein", "cfRNA counts and plasma protein NPX")

# 6. shape and scale table --------------------------------------------------
b, _ = g.methylation_beta(N, tf_of(0), rng(9))
rows = [g.describe("fragment_hist (counts)", g.fragment_hist(N, tf_of(0), rng(1))),
        g.describe("end_motif (counts)", h),
        g.describe("bin_coverage (counts)", g.bin_coverage(N, tf_of(0), rng(3))[0]),
        g.describe("meth_counts (cfMeDIP)", cnt), g.describe("meth_beta (array/WGBS)", b),
        g.describe("cfrna (counts)", rna), g.describe("protein (NPX)", npx)]
df = pd.DataFrame(rows).round(3)
(OUT / "SYNTHETIC_summary.md").write_text(
    "> SYNTHETIC / MOCK. Shapes use 300 samples; scale depends on assumed depth.\n\n" + df.to_markdown(index=False) + "\n")
print(df.to_string(index=False))
