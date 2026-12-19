"""Entry point. `python3 run.py --quick` (smoke) or `python3 run.py` (full). Writes results/results.json.

Pipeline: for each (seed, sigma): build world -> noisy observation -> build slates with every
arm (slates do NOT depend on gamma) -> score each slate set under every gamma with the
ground-truth utility. Grid values are TUNED on separate tuning seeds, then evaluated on eval seeds."""
import argparse, json, time
import numpy as np
import sim, rerankers as R

GAMMAS, SIGMAS = [0.0, 0.2, 0.5, 0.8], [0.0, 0.5, 1.0, 2.0]
GRID = dict(MMR=[.2, .4, .6, .8, .9, .95], DPP=[.5, 1, 2, 3, 5, 8], CAL=[.5, 1, 2, 4, 8, 16], DB=[.8, .6, .4])


def build_slates(world, rhat, cand):
    """Returns {arm_name: (n_users, K) array of item ids}."""
    out = {}
    n = world["n_users"]
    def run(name, fn):
        out[name] = np.array([cand[u][fn(u, rhat[u, cand[u]], cand[u])] for u in range(n)])
    run("pointwise", lambda u, r, c: R.pointwise(r))
    for lam in GRID["MMR"]:
        run("MMR:%g" % lam, lambda u, r, c, lam=lam: R.mmr(r, world["S_est"][np.ix_(c, c)], lam))
    for th in GRID["DPP"]:
        run("DPP:%g" % th, lambda u, r, c, th=th: R.dpp(r, world["S_est"][np.ix_(c, c)], th))
    for w in GRID["CAL"]:
        run("CAL:%g" % w, lambda u, r, c, w=w: R.calibrated(r, world["cat"][c], world["hist_mix"][u], w))
    for m in GRID["DB"]:
        run("DB:%g" % m, lambda u, r, c, m=m: R.demand_balance(r, world["hot"][c], m))
    return out


def evaluate(seed, n_users, sigma, sidx):
    world = sim.make_world(seed, n_users)
    rhat, cand = sim.observe(world, sigma, seed * 10 + sidx + 7)
    slates = build_slates(world, rhat, cand)
    return {g: {a: sim.metrics(world, s, cand, g) for a, s in slates.items()} for g in GAMMAS}


def mean_over(m):
    return {k: float(np.mean(v)) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    tune_seeds, eval_seeds = ([100], [0, 1]) if a.quick else ([100, 101, 102], list(range(6)))
    n_tune, n_eval = (40, 60) if a.quick else (150, 250)

    # ---- 1. tuning: best grid value per family per (gamma, sigma) on tuning seeds
    chosen = {}
    for si, sg in enumerate(SIGMAS):
        res = [evaluate(s, n_tune, sg, si) for s in tune_seeds]
        for g in GAMMAS:
            for fam in ("MMR", "DPP", "CAL"):
                best = max(GRID[fam], key=lambda p: np.mean([np.mean(r[g]["%s:%g" % (fam, p)]["utility"]) for r in res]))
                chosen["%g|%g|%s" % (g, sg, fam)] = best
    print("tuned in %.0fs" % (time.time() - t0), flush=True)

    # ---- 2. evaluation: per-seed means for every arm/gamma/sigma/metric
    per_seed = {}   # key "sigma|gamma|arm" -> {metric: [per-seed means]}
    for si, sg in enumerate(SIGMAS):
        for s in eval_seeds:
            r = evaluate(s, n_eval, sg, si)
            for g in GAMMAS:
                for arm, m in r[g].items():
                    d = per_seed.setdefault("%g|%g|%s" % (sg, g, arm), {})
                    for k, v in mean_over(m).items():
                        d.setdefault(k, []).append(v)
        print("eval sigma=%g done %.0fs" % (sg, time.time() - t0), flush=True)

    def arm_for(fam, g, sg):   # tuned arm name
        return "%s:%g" % (fam, chosen["%g|%g|%s" % (g, sg, fam)])
    def pd(sg, g, arm, base="pointwise", metric="utility"):
        x = np.array(per_seed["%g|%g|%s" % (sg, g, arm)][metric]) - np.array(per_seed["%g|%g|%s" % (sg, g, base)][metric])
        return float(x.mean()), float(x.std(ddof=1))
    def beats(dm, ds): return dm > 0 and dm > ds

    out = dict(config=dict(eval_seeds=eval_seeds, tune_seeds=tune_seeds, n_eval=n_eval, n_tune=n_tune, grid=GRID,
                           gammas=GAMMAS, sigmas=SIGMAS, quick=a.quick), chosen=chosen, per_seed=per_seed)
    # ---- 3. pre-registered rules
    R_ = {}
    r1 = {}
    for sg in (0.0, 0.5, 1.0):
        best = {f: pd(sg, 0.8, arm_for(f, 0.8, sg)) for f in ("MMR", "DPP", "CAL")}
        r1[str(sg)] = dict(diffs=best, any_beats=any(beats(*v) for v in best.values()))
    R_["R1"] = dict(detail=r1, pass_=all(v["any_beats"] for v in r1.values()))
    r2 = {f: pd(0.0, 0.0, arm_for(f, 0.0, 0.0)) for f in ("MMR", "DPP", "CAL")}
    R_["R2"] = dict(detail=r2, pass_=all(v[0] <= 1e-12 for v in r2.values()))
    R_["R2b"] = {f: pd(2.0, 0.0, arm_for(f, 0.0, 2.0)) for f in ("MMR", "DPP", "CAL")}
    cells, ok = {}, 0
    for sg in SIGMAS:
        for g in GAMMAS:
            dm, ds = pd(sg, g, arm_for("DPP", g, sg), base=arm_for("MMR", g, sg))
            within = abs(dm) <= ds; ok += within
            cells["%g|%g" % (sg, g)] = dict(mean=dm, std=ds, within=bool(within))
    R_["R3"] = dict(cells=cells, n_within=ok, pass_=ok >= 12)
    r4 = {}
    for name, arm in (("MMR", "MMR:0.6"), ("DPP", "DPP:2")):
        base = lambda met: np.mean(per_seed["0.5|0|pointwise"][met])
        me = lambda met: np.mean(per_seed["0.5|0|%s" % arm][met])
        rel = lambda met: (me(met) - base(met)) / base(met)
        r4[name] = dict(ild_opt_rel=rel("ild_opt"), ild_alt_rel=rel("ild_alt"), ild_cat_rel=rel("ild_cat"),
                        util_diff=pd(0.5, 0.0, arm))
        r4[name]["pass_"] = bool(r4[name]["ild_opt_rel"] >= .10 and r4[name]["util_diff"][0] <= 0 and r4[name]["ild_opt_rel"] > r4[name]["ild_alt_rel"])
    R_["R4"] = dict(detail=r4, pass_=all(v["pass_"] for v in r4.values()))
    hp = np.mean(per_seed["0.5|0|pointwise"]["hot_top3"]); hd = np.mean(per_seed["0.5|0|DB:0.6"]["hot_top3"])
    R_["R5"] = dict(hot_top3_pointwise=hp, hot_top3_DB06=hd, rel_cut=float((hp - hd) / hp),
                    util_diff_gamma0=pd(0.5, 0.0, "DB:0.6"), util_diff_gamma05=pd(0.5, 0.5, "DB:0.6"))
    R_["R5"]["pass_"] = bool(R_["R5"]["rel_cut"] >= .30 and R_["R5"]["util_diff_gamma0"][0] < 0)
    def best_gain(sg):  # per-seed gain of best tuned family (best chosen by mean) at gamma .5
        fam = max(("MMR", "DPP", "CAL"), key=lambda f: pd(sg, .5, arm_for(f, .5, sg))[0])
        x = np.array(per_seed["%g|0.5|%s" % (sg, arm_for(fam, .5, sg))]["utility"]) - np.array(per_seed["%g|0.5|pointwise" % sg]["utility"])
        return x
    d = best_gain(2.0) - best_gain(0.0)
    R_["R6"] = dict(gain_sigma0=float(best_gain(0.0).mean()), gain_sigma2=float(best_gain(2.0).mean()),
                    diff_mean=float(d.mean()), diff_std=float(d.std(ddof=1)), pass_=bool(beats(d.mean(), d.std(ddof=1))))
    out["rules"] = R_
    # headline table: utility mean+-std per arm (tuned + fixed) per cell
    tab = {}
    for sg in SIGMAS:
        for g in GAMMAS:
            row = {"pointwise": per_seed["%g|%g|pointwise" % (sg, g)]["utility"]}
            for f in ("MMR", "DPP", "CAL"):
                row["tuned " + f] = per_seed["%g|%g|%s" % (sg, g, arm_for(f, g, sg))]["utility"]
            row["DB:0.6"] = per_seed["%g|%g|DB:0.6" % (sg, g)]["utility"]
            tab["%g|%g" % (sg, g)] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in row.items()}
    out["utility_table"] = tab
    out["elapsed_s"] = time.time() - t0
    json.dump(out, open("results/results%s.json" % ("_quick" if a.quick else ""), "w"), indent=1)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) else None) for k, v in R_.items()}))
    print("elapsed %.0fs" % out["elapsed_s"])


if __name__ == "__main__":
    main()
