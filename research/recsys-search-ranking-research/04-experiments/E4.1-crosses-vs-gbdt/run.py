"""E4.1 driver. python run.py --quick  (smoke)   |   python run.py  (full)
For each (strength, seed): build data, give every arm the same tuning budget
(4 random configs, chosen on VALIDATION NDCG@5), score the winner once on TEST."""
import argparse, itertools, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from data import make_dataset, temporal_split, Prep, ndcg_at_k, D
from nn import LR, MLP, MLPBucket, DCN, DLRM, fit, predict, n_params

N_CONFIGS = 4
NN_GRID = {"lr": [3e-3, 1e-2, 3e-2], "l2": [0.0, 1e-5, 1e-4], "hidden": [32, 64]}
HGB_GRID = {"lr": [0.05, 0.1], "leaves": [8, 15, 31], "l2": [0.0, 1.0]}
NN_ARMS = {
    "LR": lambda rng, h: LR(D, rng),
    "MLP": lambda rng, h: MLP(D, rng, hidden=h),
    "MLP+bucket": lambda rng, h: MLPBucket(D, rng, hidden=h),
    "DCN-full": lambda rng, h: DCN(D, rng, hidden=h),
    "DCN-lowrank": lambda rng, h: DCN(D, rng, hidden=h, rank=4),
    "DLRM": lambda rng, h: DLRM(D, rng, hidden=h),
}
ARMS = list(NN_ARMS) + ["HGB-raw", "HGB+gap"]


def draw_configs(grid, rng):
    allc = list(itertools.product(*grid.values()))
    pick = rng.choice(len(allc), size=N_CONFIGS, replace=False)
    return [dict(zip(grid, allc[i])) for i in pick]


def metrics(score, y):
    return {"ndcg5": ndcg_at_k(score, y), "auc": float(roc_auc_score(y, score))}


def run_one(strength, seed, n_groups, epochs):
    X, y, Gf = make_dataset(n_groups, strength, seed)
    tr, va, te = temporal_split(n_groups)
    pr = Prep(X[tr])
    Xd, Xb = pr.dense(X), pr.buckets(X)
    out = {}
    for arm in ARMS:
        rng = np.random.RandomState(1000 * seed + 17)  # same tuning draw for every arm (equal budget)
        best = None
        for ci, cfg in enumerate(draw_configs(HGB_GRID if arm.startswith("HGB") else NN_GRID, rng)):
            if arm.startswith("HGB"):
                F = np.column_stack([X, Gf]) if arm == "HGB+gap" else X
                m = HistGradientBoostingClassifier(learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                                   l2_regularization=cfg["l2"], max_iter=150,
                                                   early_stopping=False, random_state=seed)
                m.fit(F[tr], y[tr])
                f = lambda s: m.decision_function(F[s])
                npar = None
            else:
                mrng = np.random.RandomState(seed * 100 + ci)
                m = NN_ARMS[arm](mrng, cfg["hidden"])
                fit(m, Xd[tr], Xb[tr], y[tr], mrng, lr=cfg["lr"], l2=cfg["l2"], epochs=epochs)
                f = lambda s: predict(m, Xd[s], Xb[s])
                npar = n_params(m)
            v = ndcg_at_k(f(va), y[va])
            if best is None or v > best[0]:
                best = (v, cfg, f(te), npar)
        res = metrics(best[2], y[te])
        res.update(val_ndcg5=best[0], cfg=best[1], n_params=best[3])
        out[arm] = res
    out["_pos_rate"] = float(y.mean())
    return out


def paired(a, b):
    """mean and sample std of per-seed paired differences a-b; 'beats' = mean>0 and mean>1*std."""
    d = np.array(a) - np.array(b)
    sd = float(d.std(ddof=1))
    return {"mean": float(d.mean()), "std": sd, "beats": bool(d.mean() > 0 and d.mean() > sd)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [0, 1] if a.quick else list(range(6))
    n_groups, epochs = (600, 3) if a.quick else (4000, 15)
    t0 = time.time()
    res = {}
    for s in [0.0, 1.0, 2.0]:
        res[str(s)] = {}
        for seed in seeds:
            res[str(s)][seed] = run_one(s, seed, n_groups, epochs)
            print("strength %.0f seed %d done (%.0fs)" % (s, seed, time.time() - t0), flush=True)
    summary = {}
    for s, per in res.items():
        summary[s] = {"pos_rate": float(np.mean([per[k]["_pos_rate"] for k in per])), "arms": {}}
        for arm in ARMS:
            for met in ("ndcg5", "auc"):
                v = [per[k][arm][met] for k in per]
                summary[s]["arms"].setdefault(arm, {})[met] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
            summary[s]["arms"][arm]["n_params"] = per[0][arm]["n_params"]
    # ---- pre-registered rules (README), paired over seeds on test NDCG@5 ----
    nd = lambda s, arm: [res[s][k][arm]["ndcg5"] for k in res[s]]
    val = lambda s, arm: np.mean([res[s][k][arm]["val_ndcg5"] for k in res[s]])
    rules = {}
    bestdcn = {s: max(["DCN-full", "DCN-lowrank"], key=lambda a_: val(s, a_)) for s in res}
    rules["best_dcn_by_val"] = bestdcn
    rules["R1_vs_LR_at_s0"] = {arm: paired(nd("0.0", arm), nd("0.0", "LR")) for arm in ARMS if arm != "LR"}
    rules["R1_pass"] = not any(v["beats"] for v in rules["R1_vs_LR_at_s0"].values())
    rules["R2_dcn_vs_mlp"] = {s: paired(nd(s, bestdcn[s]), nd(s, "MLP")) for s in res}
    rules["R2_pass"] = (rules["R2_dcn_vs_mlp"]["1.0"]["beats"] and rules["R2_dcn_vs_mlp"]["2.0"]["beats"]
                        and not rules["R2_dcn_vs_mlp"]["0.0"]["beats"])
    neural = [x for x in NN_ARMS]
    rules["R3_neural_vs_hgbgap_s2"] = {arm: paired(nd("2.0", arm), nd("2.0", "HGB+gap")) for arm in neural}
    rules["R3_hgbgap_vs_hgbraw_s2"] = paired(nd("2.0", "HGB+gap"), nd("2.0", "HGB-raw"))
    rules["R3_pass"] = (not any(v["beats"] for v in rules["R3_neural_vs_hgbgap_s2"].values())
                        and rules["R3_hgbgap_vs_hgbraw_s2"]["beats"])
    rules["R4_dcn_vs_bucketmlp"] = {s: paired(nd(s, bestdcn[s]), nd(s, "MLP+bucket")) for s in res}
    b1, b2 = rules["R4_dcn_vs_bucketmlp"]["1.0"]["beats"], rules["R4_dcn_vs_bucketmlp"]["2.0"]["beats"]
    rules["R4_verdict"] = "H2 supported" if not (b1 or b2) else ("H2 rejected" if (b1 and b2) else "inconclusive")
    rules["R5_dlrm_vs_mlp"] = {s: {"dlrm_minus_mlp": paired(nd(s, "DLRM"), nd(s, "MLP")),
                                   "mlp_minus_dlrm": paired(nd(s, "MLP"), nd(s, "DLRM"))} for s in ("1.0", "2.0")}
    rules["R5_pass"] = not any(x["dlrm_minus_mlp"]["beats"] or x["mlp_minus_dlrm"]["beats"]
                               for x in rules["R5_dlrm_vs_mlp"].values())
    elapsed = time.time() - t0
    out = "results/results_quick.json" if a.quick else "results/results.json"
    json.dump({"summary": summary, "rules": rules, "per_seed": res, "elapsed_s": elapsed, "seeds": seeds,
               "n_groups": n_groups, "epochs": epochs}, open(out, "w"), indent=1)
    print("\nNDCG@5 mean+-std over seeds")
    for s in summary:
        print("strength", s, "pos_rate %.3f" % summary[s]["pos_rate"])
        for arm in ARMS:
            m = summary[s]["arms"][arm]
            print("  %-12s NDCG %.4f +- %.4f  AUC %.4f +- %.4f" % (arm, m["ndcg5"]["mean"], m["ndcg5"]["std"],
                                                                   m["auc"]["mean"], m["auc"]["std"]))
    for k in ("R1_pass", "R2_pass", "R3_pass", "R4_verdict", "R5_pass", "best_dcn_by_val"):
        print(k, rules[k])
    print("elapsed %.0fs -> %s" % (elapsed, out))
    if not a.quick:
        figure(summary)


def figure(summary):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.1
    for i, arm in enumerate(ARMS):
        mu = [summary[s]["arms"][arm]["ndcg5"]["mean"] for s in summary]
        sd = [summary[s]["arms"][arm]["ndcg5"]["std"] for s in summary]
        ax.bar(np.arange(3) + (i - 3.5) * w, mu, w, yerr=sd, label=arm)
    ax.set_xticks(range(3)); ax.set_xticklabels(["s=0 none", "s=1 medium", "s=2 strong"])
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("test NDCG@5"); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig("results/ndcg5.png", dpi=120)


if __name__ == "__main__":
    main()
