import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "results" / "confirmatory" / "per_run.csv")
g = df.groupby(["crop", "frac"])[["r_vm2", "r_base"]].mean().reset_index()
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (c, h) in zip(axs, g.groupby("crop")):
    ax.plot(h.frac, h.r_vm2, "o-", color="#2a6fbb", label="VirTues-M2 tokens + ridge")
    ax.plot(h.frac, h.r_base, "s--", color="#c4572c", label="mean intensities + ridge")
    ax.set_title(f"crop {c}"); ax.set_xlabel("fraction of other markers kept"); ax.invert_xaxis(); ax.grid(alpha=.3)
axs[0].set_ylabel("held-out marker, Pearson r (spatial CV)"); axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "results" / "e55_marker_completion.png", dpi=150)
