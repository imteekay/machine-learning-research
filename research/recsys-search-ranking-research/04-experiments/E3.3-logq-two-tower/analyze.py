"""Apply the pre-registered rules to results/results.json; print table; save figure."""
import json, numpy as np
from scipy import stats
R = json.load(open("results/results.json"))
arms, M = R["arms"], ["recall", "ndcg", "incity_recall", "tail_recall", "head_recall", "coverage", "pop_lift"]
def col(a, m): return np.array([r[m] for r in arms[a]])
print("best tau", R["best_tau"])
print("%-16s" % "arm" + "".join("%15s" % m for m in M))
for a in arms:
    print("%-16s" % a + "".join("  %6.4f+-%.4f" % (col(a, m).mean(), col(a, m).std(ddof=1)) for m in M))
for b in ["pop/global", "pop/home-city"]:
    print("%-16s" % b + "".join("  %6.4f        " % np.mean([R["baselines"][s][b][m] for s in R["baselines"]]) for m in M))
def paired(a, b, m):
    d = col(a, m) - col(b, m); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    rel = d.mean() / col(b, m).mean()
    return rel, (d.mean() - h) / col(b, m).mean(), (d.mean() + h) / col(b, m).mean()
print("\nH1 (global/random vs none/random), relative diff [95% CI]")
for m in ["tail_recall", "coverage", "head_recall", "recall"]:
    print(" ", m, "%+.3f [%+.3f, %+.3f]" % paired("global/random", "none/random", m))
print("H2 (cond/grouped vs global/grouped)")
for m in ["incity_recall", "tail_recall", "recall"]:
    print(" ", m, "%+.3f [%+.3f, %+.3f]" % paired("cond/grouped", "global/grouped", m))
print("H3 stream/random vs global/random tail_recall rel diff %+.3f" % (col("stream/random", "tail_recall").mean() / col("global/random", "tail_recall").mean() - 1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for k, m in enumerate(["recall", "tail_recall", "coverage"]):
    ax[k].bar(range(len(arms)), [col(a, m).mean() for a in arms], yerr=[col(a, m).std(ddof=1) for a in arms], color="#4477aa")
    ax[k].set_xticks(range(len(arms))); ax[k].set_xticklabels(list(arms), rotation=60, ha="right", fontsize=8); ax[k].set_title(m + "@20 (mean +- sd, 5 seeds)")
plt.tight_layout(); plt.savefig("results/arms.png", dpi=120)
