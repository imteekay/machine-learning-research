"""D0 runner. Stages 2-6 write results/stageN.csv; verdicts against pre-registered thresholds go to results/summary.json.

    uv run python -I scripts/run_d0.py --stage all            # confirmatory: seeds 0..19
    uv run python -I scripts/run_d0.py --stage all --quick    # pilot: seeds 1000..1004, smaller grids
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfdna_planted_mini.evaluate import auc, bootstrap_sens_ci, detection_limit, mean_ci, sens_at_spec  # noqa: E402
from cfdna_planted_mini.interpret import (  # noqa: E402
    ablation_vs_random, batch_probe_auc, feature_importance, recovery_auroc, topk_overlap)
from cfdna_planted_mini.models import VIEWS, fit_model, fit_stacking  # noqa: E402
from cfdna_planted_mini.simulate import N_FEATURES, N_FRAG, WorldParams, build_structure, make_cohort, null_pool  # noqa: E402

# ---- Pre-registered thresholds (fixed before the confirmatory run; see README) ----
H1_GAP_MIN = 0.20  # reversed-test gap needed for >=1 model class at s=2, c in {0.9, 0.99}
H1_GAP_MAX = 0.05  # gap allowed for ALL model classes when s=0 or c=0.5
H2_MONO_TOL = 0.05  # allowed drop in the mean sensitivity curve along tumor fraction
H2_LIMIT_SD_LOG10 = 0.30  # max sd of log10(detection limit) across worlds
H2_SHUFFLE_MAX = 0.12  # shuffled-label sensitivity at 95% spec must stay below this (chance = 0.05)
H2_HALF_GAIN_RATIO = (1.5, 3.0)  # halving the gain must raise the detection limit by this factor
H3_GAIN_DIFF_MIN = 0.05  # AUC gain at rho=0 minus at rho=0.8 (stacking vs best single view)
H4_OVERLAP_MIN = 0.40  # top-|B| overlap with batch features in the batch-reliant model (chance ~0.14)
H4_PROBE_MIN = 0.90  # batch probe AUC for "decodable"
H4_FRACTION = 0.80  # fraction of worlds that must satisfy a per-world criterion

TF_GRID = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1]
N_TRAIN, N_TEST = 600, 600

st = build_structure()


def seeds(quick):
    return list(range(1000, 1005)) if quick else list(range(20))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tf_grid_test(prm, rng, n_case=100, n_ctrl=300):
    """Controls once + cases at each tumor fraction of the grid. Returns dict tf -> (X, y)."""
    ctrl = make_cohort(st, prm, n_ctrl, rng, 0.5, frac_cases=0.0)
    out = {}
    for tf in TF_GRID:
        cs = make_cohort(st, prm, n_case, rng, 0.5, tf_fixed=tf, frac_cases=1.0)
        out[tf] = (np.vstack([cs["X"], ctrl["X"]]), np.r_[np.ones(n_case), np.zeros(n_ctrl)].astype(int))
    return out


# ------------------------------ stage 2 ------------------------------
def stage2(quick):
    rows, prm = [], WorldParams()
    for seed in seeds(quick):
        rng = np.random.default_rng(seed)
        tr = make_cohort(st, prm, N_TRAIN, rng, 0.5)
        grid = tf_grid_test(prm, rng)
        for kind in ["lr", "hgb"]:
            for view in VIEWS:
                for shuffle in ([False, True] if (kind == "lr" and view == "fused") else [False]):
                    m = fit_model(tr["X"], tr["y"], kind, view, seed, shuffle_labels=shuffle)
                    for tf, (X, y) in grid.items():
                        s, sp = sens_at_spec(m, X, y)
                        rows.append(dict(seed=seed, model=kind, view=view, shuffled=shuffle, gain=1.0, tf=tf, sens=s, spec=sp))
        # half-gain sensitivity analysis (lr only)
        half = prm.with_(gain_frag=prm.gain_frag / 2, gain_meth=prm.gain_meth / 2, gain_cnv=prm.gain_cnv / 2)
        tr_h, grid_h = make_cohort(st, half, N_TRAIN, rng, 0.5), tf_grid_test(half, rng)
        for view in VIEWS:
            m = fit_model(tr_h["X"], tr_h["y"], "lr", view, seed)
            for tf, (X, y) in grid_h.items():
                s, sp = sens_at_spec(m, X, y)
                rows.append(dict(seed=seed, model="lr", view=view, shuffled=False, gain=0.5, tf=tf, sens=s, spec=sp))
        log(f"stage2 seed {seed}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/stage2.csv", index=False)
    return df


def verdict2(df):
    real = df[~df.shuffled & (df.gain == 1.0)]
    curve = real.groupby(["model", "view", "tf"]).sens.mean().reset_index()
    worst_drop = 0.0
    for _, g in curve.groupby(["model", "view"]):
        worst_drop = max(worst_drop, float(np.max(np.maximum.accumulate(g.sens.values) - g.sens.values)))
    lim = {}
    for (model, view), g in real.groupby(["model", "view"]):
        per_seed = [detection_limit(TF_GRID, h.sort_values("tf").sens.values) for _, h in g.groupby("seed")]
        lim[f"{model}:{view}"] = per_seed
    sd = {k: float(np.nanstd(np.log10(v))) for k, v in lim.items()}
    shuf = df[df.shuffled].groupby("tf").sens.mean().max()
    ratios = {}
    for view in VIEWS:
        full = df[(~df.shuffled) & (df.gain == 1.0) & (df.model == "lr") & (df.view == view)].groupby("tf").sens.mean().values
        hal = df[(df.gain == 0.5) & (df.view == view)].groupby("tf").sens.mean().values
        ratios[view] = detection_limit(TF_GRID, hal) / detection_limit(TF_GRID, full)
    ok = (worst_drop <= H2_MONO_TOL and max(sd.values()) <= H2_LIMIT_SD_LOG10 and shuf <= H2_SHUFFLE_MAX
          and all(H2_HALF_GAIN_RATIO[0] <= r <= H2_HALF_GAIN_RATIO[1] for r in ratios.values()))
    return dict(supported=bool(ok), worst_monotonic_drop=worst_drop, sd_log10_limit=sd, shuffled_max_sens=float(shuf),
                half_gain_limit_ratio=ratios,
                detection_limit_mean={k: float(np.nanmean(v)) for k, v in lim.items()})


# ------------------------------ stage 3 ------------------------------
def stage3(quick):
    rows = []
    cs_grid = [0.5, 0.9, 0.99] if quick else [0.5, 0.7, 0.9, 0.99]
    ss_grid = [0.0, 2.0] if quick else [0.0, 1.0, 2.0]
    for seed in seeds(quick):
        for s in ss_grid:
            prm = WorldParams(batch_strength=s)
            for c in cs_grid:
                rng = np.random.default_rng(seed * 1000 + int(s * 10) * 100 + int(c * 100))
                tr = make_cohort(st, prm, N_TRAIN, rng, c)
                tests = {"independent": make_cohort(st, prm, N_TEST, rng, 0.5),
                         "unreversed": make_cohort(st, prm, N_TEST, rng, c),
                         "reversed": make_cohort(st, prm, N_TEST, rng, 1 - c)}
                models = {k: fit_model(tr["X"], tr["y"], k, "fused", seed) for k in ["lr", "hgb", "mlp"]}
                if s == 2.0 and c == 0.9:
                    models["lr_shuffled"] = fit_model(tr["X"], tr["y"], "lr", "fused", seed, shuffle_labels=True)
                for name, m in models.items():
                    for tname, t in tests.items():
                        sens, spec = sens_at_spec(m, t["X"], t["y"])
                        rows.append(dict(seed=seed, s=s, c=c, model=name, test=tname, sens=sens, spec=spec,
                                         auc=auc(m, t["X"], t["y"])))
                # batch-only oracle: score = "is in batch A" (what a pure shortcut would predict)
                for tname, t in tests.items():
                    from sklearn.metrics import roc_auc_score
                    rows.append(dict(seed=seed, s=s, c=c, model="batch_only", test=tname, sens=np.nan, spec=np.nan,
                                     auc=roc_auc_score(t["y"], 1 - t["batch"])))
        log(f"stage3 seed {seed}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/stage3.csv", index=False)
    return df


def verdict3(df):
    d = df[df.model.isin(["lr", "hgb", "mlp"])]
    piv = d.pivot_table(index=["s", "c", "model"], columns="test", values="sens", aggfunc="mean")
    piv["gap"] = piv["unreversed"] - piv["reversed"]
    gaps = piv["gap"].reset_index()
    strong = gaps[(gaps.s == 2.0) & (gaps.c >= 0.9)].groupby("c").gap.max()
    null_cells = gaps[(gaps.s == 0.0) | (gaps.c == 0.5)]
    ok_strong = bool((strong >= H1_GAP_MIN).all())
    ok_null = bool((null_cells.gap.abs() <= H1_GAP_MAX).all())
    # monotone in c at s=2 for the model with the largest gap
    best = gaps[gaps.s == 2.0].groupby("model").gap.max().idxmax()
    curve = gaps[(gaps.s == 2.0) & (gaps.model == best)].sort_values("c").gap.values
    mono = bool(np.all(np.diff(curve) >= -0.03))
    spec_rev = d[(d.test == "reversed") & (d.s == 2.0) & (d.c == 0.99)].groupby("model").spec.mean().to_dict()
    return dict(supported=bool(ok_strong and ok_null and mono), strong_gap_by_c=strong.to_dict(),
                max_abs_gap_null_cells=float(null_cells.gap.abs().max()), monotone_in_c=mono, model_with_largest_gap=best,
                reversed_test_realized_spec_s2_c99=spec_rev,
                shuffled_auc_s2_c09=float(df[(df.model == "lr_shuffled")].auc.mean()) if (df.model == "lr_shuffled").any() else None)


# ------------------------------ stage 4 ------------------------------
def stage4(quick):
    rows = []
    rho_grid = [0.0, 0.8] if quick else [0.0, 0.4, 0.8]
    for seed in seeds(quick):
        for rho in rho_grid:
            prm = WorldParams(batch_strength=0.0, rho=rho)
            rng = np.random.default_rng(seed * 100 + int(rho * 10))
            tr = make_cohort(st, prm, N_TRAIN, rng, 0.5)
            grid = tf_grid_test(prm, rng)
            single = {v: fit_model(tr["X"], tr["y"], "lr", v, seed) for v in ["frag", "meth", "cnv"]}
            fusion = {"concat_lr": fit_model(tr["X"], tr["y"], "lr", "fused", seed), "stacking": fit_stacking(tr["X"], tr["y"], seed),
                      "mlp": fit_model(tr["X"], tr["y"], "mlp", "fused", seed)}
            for tf, (X, y) in grid.items():
                a = {v: auc(m, X, y) for v, m in single.items()}
                best = max(a.values())
                for name, m in fusion.items():
                    rows.append(dict(seed=seed, rho=rho, tf=tf, fusion=name, auc_fusion=auc(m, X, y), auc_best_single=best,
                                     gain=auc(m, X, y) - best))
        log(f"stage4 seed {seed}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/stage4.csv", index=False)
    return df


def verdict4(df):
    prim = df[df.fusion == "stacking"]
    per = {}
    for rho, g in prim.groupby("rho"):
        per[rho] = {tf: mean_ci(h.gain.values) for tf, h in g.groupby("tf")}
    peak_tf = max(per[0.0], key=lambda t: per[0.0][t][0])
    gain0, lo0, _ = per[0.0][peak_tf]
    hi_rho = max(per)
    gain_hi = per[hi_rho][peak_tf][0]
    interior = TF_GRID[0] < peak_tf < TF_GRID[-1]
    ever_wins = any(v[1] > 0 for r in per.values() for v in r.values())
    ok = bool(lo0 > 0 and interior and (gain0 - gain_hi) >= H3_GAIN_DIFF_MIN)
    other = {n: float(g[g.rho == 0.0].groupby("tf").gain.mean().max()) for n, g in df.groupby("fusion")}
    return dict(supported=ok, refuted_never_beats_best_single=bool(not ever_wins), peak_tf=peak_tf, gain_rho0=gain0,
                gain_rho0_ci_low=lo0, gain_high_rho=gain_hi, high_rho=hi_rho, peak_gain_rho0_by_fusion=other)


# ------------------------------ stage 5 ------------------------------
def stage5(quick):
    rows = []
    for seed in seeds(quick):
        for c, n_tr in [(0.5, N_TRAIN), (0.99, N_TRAIN), (0.5, 3000), (0.99, 3000)]:
            prm = WorldParams(batch_strength=2.0)
            rng = np.random.default_rng(seed * 100 + int(c * 100) + n_tr)
            tr = make_cohort(st, prm, n_tr, rng, c)
            te = make_cohort(st, prm, N_TEST, rng, 0.5)
            m = fit_model(tr["X"], tr["y"], "mlp", "fused", seed)
            imp = feature_importance(m, te["X"], te["y"])
            pool = null_pool(st)
            eff_b, null95_b, pct_b = ablation_vs_random(m, te["X"], st.b_idx, pool, 100 if not quick else 40, rng)
            eff_t, null95_t, pct_t = ablation_vs_random(m, te["X"], rng.choice(st.t_idx, len(st.b_idx), replace=False), pool, 100 if not quick else 40, rng)
            rows.append(dict(seed=seed, c=c, n_train=n_tr, recovery_auroc_T=recovery_auroc(imp, st.t_idx, np.r_[st.b_idx, np.arange(N_FRAG)]),
                             overlap_topk_B=topk_overlap(imp, st.b_idx), probe_auc_batch=batch_probe_auc(m, te["X"], te["batch"]),
                             eff_B=eff_b, null95_B=null95_b, B_above_null=eff_b > null95_b,
                             eff_T=eff_t, null95_T=null95_t, T_above_null=eff_t > null95_t,
                             auc_independent=auc(m, te["X"], te["y"])))
        log(f"stage5 seed {seed}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/stage5.csv", index=False)
    return df


def verdict5(df):
    out = _v5(df[df.n_train == N_TRAIN])  # primary, pre-registered sample size
    out["exploratory_n_train_3000"] = _v5(df[df.n_train == 3000])
    return out


def _v5(df):
    u, b = df[df.c == 0.5], df[df.c == 0.99]
    used_t = float(u.T_above_null.mean())  # tumor group detected as used (unconfounded model)
    decodable_unused = float(((u.probe_auc_batch >= H4_PROBE_MIN) & (~u.B_above_null)).mean())
    used_b = float(b.B_above_null.mean())  # batch group detected as used (confounded model)
    b_over_t = bool(np.median(b.eff_B - b.eff_T) > 0)
    ov = float(b.overlap_topk_B.median())
    ok = bool(used_t >= H4_FRACTION and decodable_unused >= H4_FRACTION and used_b >= H4_FRACTION and b_over_t and ov >= H4_OVERLAP_MIN)
    return dict(supported=ok, frac_worlds_T_ablation_above_null_unconfounded=used_t,
                frac_worlds_decodable_not_used_unconfounded=decodable_unused,
                frac_worlds_B_ablation_above_null_confounded=used_b, median_effB_minus_effT_confounded=float(np.median(b.eff_B - b.eff_T)),
                median_topk_overlap_B_confounded=ov, chance_overlap=float(len(st.b_idx) / N_FEATURES),
                median_probe_auc_unconfounded=float(u.probe_auc_batch.median()), median_probe_auc_confounded=float(b.probe_auc_batch.median()),
                diagnostic_only_single_feature_recovery_auroc_T_unconfounded=float(u.recovery_auroc_T.median()))


# ------------------------------ stage 6 ------------------------------
def stage6(quick):
    rows, prm = [], WorldParams(batch_strength=1.0)
    ns = [20, 50, 100, 200, 500]
    for seed in seeds(quick):
        rng = np.random.default_rng(seed + 777)
        tr = make_cohort(st, prm, N_TRAIN, rng, 0.5)
        m = fit_model(tr["X"], tr["y"], "lr", "fused", seed)
        big = make_cohort(st, prm, 6000, rng, 0.5)
        sc, thr = m.score(big["X"]), m.threshold(0.95)
        pos_all, neg = sc[big["y"] == 1], sc[big["y"] == 0]
        tf_pos = big["tf"][big["y"] == 1]
        for n in ns:
            for subset, mask in [("all_tf", np.ones_like(tf_pos, bool)), ("low_tf_lt_1pct", tf_pos < 0.01)]:
                pos = rng.choice(pos_all[mask], n)
                lo, hi = bootstrap_sens_ci(pos, neg, thr, rng=rng)
                nneg = rng.choice(neg, n)
                spec_ci = np.percentile((rng.choice(nneg, (300, n)) <= thr).mean(axis=1), [2.5, 97.5])
                rows.append(dict(seed=seed, n=n, subset=subset, sens=float(np.mean(pos > thr)), sens_ci_halfwidth=(hi - lo) / 2,
                                 spec_ci_halfwidth=float((spec_ci[1] - spec_ci[0]) / 2)))
        log(f"stage6 seed {seed}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/stage6.csv", index=False)
    tab = df.groupby(["subset", "n"])[["sens", "sens_ci_halfwidth", "spec_ci_halfwidth"]].mean().round(3).reset_index()
    tab.to_csv(ROOT / "results/stage6_table.csv", index=False)
    return df, tab.to_dict("records")


STAGES = {"2": (stage2, verdict2, "H2"), "3": (stage3, verdict3, "H1"), "4": (stage4, verdict4, "H3"), "5": (stage5, verdict5, "H4")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    path = ROOT / ("results/summary_quick.json" if a.quick else "results/summary.json")
    summary = json.loads(path.read_text()) if path.exists() else {}
    todo = list("23456") if a.stage == "all" else [a.stage]
    for sid in todo:
        t0 = time.time()
        if sid == "6":
            _, tab = stage6(a.quick)
            summary["stage6_ci_table"] = tab
        else:
            run, ver, h = STAGES[sid]
            df = run(a.quick)
            summary[h] = ver(df)
            log(f"{h}: supported={summary[h]['supported']}")
        summary["mode"] = "quick" if a.quick else "confirmatory"
        path.write_text(json.dumps(summary, indent=2, default=float))
        log(f"stage {sid} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
