"""Entry point.  python run.py --quick   (smoke)   |   python run.py   (full)"""
import argparse, json, time
import numpy as np
from scipy import stats
import market as M, estimators as E

NAMES = ["CR", "LR", "Cluster", "CUPED", "Interleave"]


def one_rep(regime, rep):
    rng = np.random.default_rng([20261219, {"demand": 0, "supply": 1, "tight": 2}[regime], rep])
    w = M.make_world(rng, regime); w["_rng"] = rng
    nu, nl = w["nu"], w["nl"]
    out = {}
    # customer-side + CUPED share one experiment (same assignment)
    ua = (rng.random(nu) < 0.5).astype(int)
    y = (M.simulate(w, user_arm=ua)[0] >= 0).astype(float)
    out["CR"] = E.customer_side(y, ua)
    out["CUPED"] = E.cuped(y, ua, w["x_pre"])
    # A/A check: second assignment, both arms control
    aa = (rng.random(nu) < 0.5).astype(int)
    out["AA"] = E.customer_side(y, aa)   # y from arm-mixed run; placeholder replaced below
    y_aa = (M.simulate(w, user_arm=np.zeros(nu, int))[0] >= 0).astype(float)
    out["AA"] = E.customer_side(y_aa, aa)
    # listing-side
    la = (rng.random(nl) < 0.5).astype(int)
    booked = M.simulate(w, list_arm=la, user_arm=None)[0]
    lb = np.zeros(nl); lb[booked[booked >= 0]] = 1
    out["LR"] = E.listing_side(lb, la, nl, nu)
    # cluster (exactly half of cities treated)
    ca = np.zeros(M.N_CITIES, int); ca[rng.permutation(M.N_CITIES)[: M.N_CITIES // 2]] = 1
    yc = (M.simulate(w, user_arm=ca[w["user_city"]])[0] >= 0).astype(float)
    out["Cluster"] = E.cluster(yc, w["user_city"], ca)
    # interleaving
    _, credit = M.simulate(w, interleave=True)
    out["Interleave"] = E.interleave_stat(credit)
    return out


def truth(regime, n):
    g = [M.global_effect(M.make_world(np.random.default_rng([99, {"demand": 0, "supply": 1, "tight": 2}[regime], i]), regime))
         for i in range(n)]
    return float(np.mean(g)), float(np.std(g, ddof=1) / np.sqrt(n))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    reps, ntruth = (10, 20) if a.quick else (200, 400)
    t0 = time.time(); res = {"config": dict(reps=reps, truth_worlds=ntruth, K=M.K, sigma_c=M.SIGMA_C,
                                            sigma_t=M.SIGMA_T, cities=M.N_CITIES)}
    for regime in ("demand", "supply", "tight"):
        gte, gte_se = truth(regime, ntruth)
        runs = [one_rep(regime, r) for r in range(reps)]
        R = {"GTE": gte, "GTE_mc_se": gte_se}
        for n in NAMES + ["AA"]:
            est = np.array([r[n][0] for r in runs]); se = np.array([r[n][1] for r in runs])
            df = 22 if n == "Cluster" else 1e9
            crit = stats.t.ppf(0.975, df)
            tgt = 0.0 if n in ("AA",) else gte
            R[n] = dict(mean=est.mean(), bias=est.mean() - tgt, relbias=(est.mean() - gte) / gte if n != "AA" else None,
                        sd=est.std(ddof=1), rmse=float(np.sqrt(((est - tgt) ** 2).mean())),
                        mc_se_mean=est.std(ddof=1) / np.sqrt(reps),
                        coverage=float((np.abs(est - tgt) <= crit * se).mean()) if n != "Interleave" else None,
                        pos_sig_rate=float((est - crit * se > 0).mean()),
                        ratio_to_gte=est.mean() / gte)
        res[regime] = R
    res["elapsed_s"] = time.time() - t0
    out = "results/results_quick.json" if a.quick else "results/results.json"
    json.dump(res, open(out, "w"), indent=1, default=float)
    for g in ("demand", "supply", "tight"):
        print(g, "GTE=%.4f+-%.4f" % (res[g]["GTE"], res[g]["GTE_mc_se"]))
        for n in NAMES + ["AA"]:
            r = res[g][n]
            print("  %-10s mean=%.4f bias=%+.4f rel=%s sd=%.4f rmse=%.4f cov=%s possig=%.2f" % (
                n, r["mean"], r["bias"], "%.2f" % r["relbias"] if r["relbias"] is not None else "-", r["sd"], r["rmse"],
                "%.2f" % r["coverage"] if r["coverage"] is not None else "-", r["pos_sig_rate"]))
    print("elapsed %.1fs" % res["elapsed_s"])
    if not a.quick:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
        for k, g in enumerate(("demand", "supply", "tight")):
            v = [res[g][n]["mean"] for n in NAMES]; e = [1.96 * res[g][n]["mc_se_mean"] for n in NAMES]
            ax[k].bar(NAMES, v, yerr=e, color="#888"); ax[k].axhline(res[g]["GTE"], color="r", label="true GTE")
            ax[k].set_title(g + "-constrained"); ax[k].tick_params(axis="x", rotation=30); ax[k].legend()
        plt.tight_layout(); plt.savefig("results/estimates.png", dpi=110)


if __name__ == "__main__":
    main()
