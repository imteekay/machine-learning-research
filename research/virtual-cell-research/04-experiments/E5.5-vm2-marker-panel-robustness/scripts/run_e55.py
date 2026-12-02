"""E5.5: does VirTues-M2 degrade more gracefully than a mean-intensity baseline when markers are removed?

Task: predict the patch-mean intensity of a held-out target marker (16x16 patch grid of one real crop) from
 (a) ridge on frozen VirTues-M2 multiplex patch tokens computed from the kept panel only,
 (b) ridge on the kept markers' own patch-mean intensities (baseline).
Usage: uv run python -I scripts/run_e55.py [--quick]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from panelrobust_mini import core  # noqa: E402
from panelrobust_mini.model import load_model  # noqa: E402

CROPS = [(1, "gene_dict_lin2023high.csv"), (2, "gene_dict_lin2023high.csv"), (3, "gene_dict_hickey2023organization.csv")]
FRACS = [1.0, 0.75, 0.5, 0.25]
K_TARGETS, SEEDS = 8, [0, 1, 2]


def embed(model, mx_kept: np.ndarray, uid_idx: np.ndarray) -> np.ndarray:
    x = torch.tensor(mx_kept, dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        out = model.forward_features(x, [None], torch.tensor(uid_idx).unsqueeze(0))
    return out["x_norm_patchtokens_multiplex"][0].float().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    k_targets, seeds, fracs, crops = (2, [0], [1.0, 0.25], CROPS[:1]) if a.quick else (K_TARGETS, SEEDS, FRACS, CROPS)
    repo = ROOT / "data" / "virtues-m2"
    model, emb = load_model(repo)
    rows, t0 = [], time.time()
    for cid, dict_csv in crops:
        raw = np.load(repo / "example_data" / f"mx_example_crop_{cid}.npy")
        names = pd.read_csv(repo / "example_data" / dict_csv)
        pid = names["protein_id" if "protein_id" in names else "uniprot_id"].values
        keep = (pid != "Exclude") & np.array([p in emb for p in pid])  # only markers with a shipped ESM-2 embedding
        mx = core.normalise_q99(core.center_crop(raw[keep]))
        mnames, uids = names["name"].values[keep], pid[keep]
        uidx = np.array([emb[u] for u in uids])
        pm = core.patch_means(mx)
        targets = core.choose_targets(pm, mnames, k_targets)
        print(f"crop {cid}: {mx.shape[0]} markers, targets {[mnames[t] for t in targets]}", flush=True)
        for t in targets:
            y = pm[t]
            for f in fracs:
                for s in ([0] if f == 1.0 else seeds):  # f=1.0 keeps every other marker: deterministic
                    kept = core.panel_subset(mx.shape[0], t, f, s)
                    r_vm2 = core.ridge_oof_pearson(embed(model, mx[kept], uidx[kept]), y)
                    r_base = core.ridge_oof_pearson(pm[kept].T, y)
                    rows.append(dict(crop=cid, target=mnames[t], frac=f, seed=s, n_kept=len(kept), r_vm2=r_vm2, r_base=r_base))
            print(f"  {mnames[t]} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / ("quick" if a.quick else "confirmatory")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_run.csv", index=False)

    # degradation relative to the full (minus target) panel, per crop x target; seeds averaged
    g = df.groupby(["crop", "target", "frac"])[["r_vm2", "r_base"]].mean().reset_index()
    full = g[g.frac == 1.0].set_index(["crop", "target"])
    g["d_vm2"] = g.apply(lambda r: r.r_vm2 - full.loc[(r.crop, r.target), "r_vm2"], axis=1)
    g["d_base"] = g.apply(lambda r: r.r_base - full.loc[(r.crop, r.target), "r_base"], axis=1)
    summ = {}
    for f in [x for x in fracs if x != 1.0]:
        for cid in sorted(g.crop.unique()):
            h = g[(g.frac == f) & (g.crop == cid)]
            diff = (h.d_vm2 - h.d_base).values  # >0: VM2 loses less than the baseline
            m, lo, hi = core.bootstrap_ci(diff)
            summ[f"crop{cid}_frac{f}"] = dict(n_targets=len(h), mean_abs_r_vm2=float(h.r_vm2.mean()), mean_abs_r_base=float(h.r_base.mean()),
                                              mean_delta_vm2=float(h.d_vm2.mean()), mean_delta_base=float(h.d_base.mean()),
                                              diff_mean=m, diff_ci95=[lo, hi])
    summ["full_panel"] = {str(c): dict(r_vm2=float(full.xs(c, level=0).r_vm2.mean()), r_base=float(full.xs(c, level=0).r_base.mean())) for c in sorted(g.crop.unique())}
    json.dump(summ, open(out / "summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
