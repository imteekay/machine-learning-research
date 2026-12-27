import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from scipy import stats
from sklearn.decomposition import PCA
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from rollout_mini.core import energy_distance, ot_pairs, fit_onestep, rollout_onestep, fit_jepa, rollout_jepa
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
out = root / "results"; out.mkdir(exist_ok=True)
e33 = root.parents[1] / "multiomics-chromatin" / "E3.3-chromatin-predicts-response" / "data"
G = sp.load_npz(e33 / "gex.npz").tocsr().astype(np.float32); obs = pd.read_parquet(e33 / "obs.parquet")
tot = np.asarray(G.sum(1)).ravel().clip(1)
Z = np.log1p(G.multiply(1e4 / tot[:, None]).toarray()).astype(np.float32)
DAY = {"rep4": 7, "rep8": 9, "rep10": 11, "rep16": 14}; days = [7, 9, 11, 14]
day = np.array([DAY[r] for r in obs.replicate.tolist()]); tgt = np.array(obs.target.tolist())
tfs = sorted(set(tgt) - {"NT"}); D = 20; NSTEP = 3
print({d: int((day == d).sum()) for d in days}, "NT per day", {d: int(((day == d) & (tgt == "NT")).sum()) for d in days}, flush=True)
rng0 = np.random.default_rng(0)
folds = np.array_split(rng0.permutation(tfs), 5 if not a.quick else 2)
seeds = [0, 1] if not a.quick else [0]
rows, recon = [], []
for f, held in enumerate(folds):
    t0 = time.time()
    train_mask = ~np.isin(tgt, held)
    pca = PCA(D, random_state=0).fit(Z[train_mask]); L = pca.transform(Z).astype(np.float32)
    def cells(p, d): return L[(tgt == p) & (day == d)]
    nt7 = cells("NT", 7).mean(0)
    shift = {p: (cells(p, 7).mean(0) - nt7) if p != "NT" else np.zeros(D, np.float32) for p in set(tgt)}
    rng = np.random.default_rng(100 + f)
    Z0, Z1, S, ST = [], [], [], []
    for p in sorted(set(tgt) - set(held)):
        for k in range(NSTEP):
            A_, B_ = cells(p, days[k]), cells(p, days[k + 1])
            if len(A_) < 100 or len(B_) < 100: continue
            x, y = ot_pairs(A_, B_, 500, rng); Z0.append(x); Z1.append(y); S.append(np.tile(shift[p], (len(x), 1))); ST.append(np.full(len(x), k))
    Z0, Z1, S, ST = np.vstack(Z0), np.vstack(Z1), np.vstack(S), np.concatenate(ST)
    nt_mu = {d: cells("NT", d).mean(0) for d in days}
    models = {s: (fit_onestep(Z0, Z1, S, ST, D, NSTEP, epochs=30 if a.quick else 60, seed=s), fit_jepa(Z0, Z1, S, ST, D, NSTEP, epochs=40 if a.quick else 80, seed=s)) for s in seeds}
    for p in held:
        z0 = cells(p, 7); z0 = z0[np.random.default_rng(f).choice(len(z0), min(500, len(z0)), replace=False)]
        obs_k = [cells(p, d) for d in days[1:]]; obs_k = [o[np.random.default_rng(f + k).choice(len(o), min(500, len(o)), replace=False)] for k, o in enumerate(obs_k)]
        preds = {"persistence": [z0] * 3, "nt_shift": [z0 + (nt_mu[d] - nt_mu[7]) for d in days[1:]]}
        for s, (A, J) in models.items():
            preds[f"onestep|{s}"] = rollout_onestep(A, z0, shift[p], [0, 1, 2], rng_seed=s)
            preds[f"jepa|{s}"] = rollout_jepa(J, z0, shift[p], [0, 1, 2])
            recon.append({"tf": p, "seed": s, "edist_decode_encode_day7": energy_distance(J.dec.predict(J.enc(torch.as_tensor(z0)).detach().numpy()), z0)})
        for name, roll in preds.items():
            for k in range(3):
                dz_pred = roll[k].mean(0) - z0.mean(0); dz_obs = obs_k[k].mean(0) - z0.mean(0)
                g_pred, g_obs = dz_pred @ pca.components_, dz_obs @ pca.components_
                pd_, od_ = (roll[k].mean(0) - nt_mu[days[k + 1]]) @ pca.components_, (obs_k[k].mean(0) - nt_mu[days[k + 1]]) @ pca.components_
                rows.append({"fold": f, "ko_specific_r": float(np.corrcoef(pd_, od_)[0, 1]) if pd_.std() > 0 else 0.0, "tf": p, "model": name.split("|")[0], "seed": name.split("|")[1] if "|" in name else "", "horizon": k + 1,
                             "edist": energy_distance(roll[k], obs_k[k]), "gene_dchange_r": float(np.corrcoef(g_pred, g_obs)[0, 1]) if g_pred.std() > 0 else 0.0})
    print("fold", f, held.tolist(), round(time.time() - t0), "s", flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "per_tf_horizon.csv", index=False)
pd.DataFrame(recon).to_csv(out / "jepa_reconstruction.csv", index=False)
g = df.groupby(["tf", "model", "horizon"])[["edist", "gene_dchange_r", "ko_specific_r"]].mean().reset_index()
piv = g.pivot_table(index="tf", columns=["model", "horizon"], values="edist")
summ = {"jepa_decode_encode_edist_day7_median": float(pd.DataFrame(recon).edist_decode_encode_day7.median()),
        "median_ko_specific_r": {m: [float(g[(g.model == m) & (g.horizon == h)].ko_specific_r.median()) for h in (1, 2, 3)] for m in ["persistence", "nt_shift", "onestep", "jepa"]},
        "median_edist": {m: [float(piv[(m, h)].median()) for h in (1, 2, 3)] for m in ["persistence", "nt_shift", "onestep", "jepa"]},
        "median_gene_dchange_r": {m: [float(g[(g.model == m) & (g.horizon == h)].gene_dchange_r.median()) for h in (1, 2, 3)] for m in ["persistence", "nt_shift", "onestep", "jepa"]}}
grow = {m: (piv[(m, 3)] / piv[(m, 1)]) for m in ["nt_shift", "onestep", "jepa"]}
summ["growth_ratio_E3_over_E1_median"] = {m: float(v.median()) for m, v in grow.items()}
d3 = (piv[("onestep", 3)] - piv[("jepa", 3)]); dg = (grow["onestep"] - grow["jepa"])
summ["jepa_better_at_h3"] = {"median_diff_onestep_minus_jepa": float(d3.median()), "n_tf_jepa_better": int((d3 > 0).sum()), "wilcoxon_p": float(stats.wilcoxon(d3).pvalue)}
summ["jepa_smaller_growth"] = {"median_diff": float(dg.median()), "n_tf_jepa_smaller": int((dg > 0).sum()), "wilcoxon_p": float(stats.wilcoxon(dg).pvalue)}
for m in ["onestep", "jepa"]:
    sk = 1 - piv[(m, 3)] / piv[("nt_shift", 3)]
    summ[f"{m}_skill_vs_nt_shift_h3"] = {"median": float(sk.median()), "n_tf_better": int((sk > 0).sum()), "wilcoxon_p": float(stats.wilcoxon(sk).pvalue)}
summ["H_holds"] = bool(summ["jepa_better_at_h3"]["wilcoxon_p"] < 0.05 and summ["jepa_better_at_h3"]["median_diff_onestep_minus_jepa"] > 0 and summ["jepa_smaller_growth"]["wilcoxon_p"] < 0.05 and summ["jepa_smaller_growth"]["median_diff"] > 0)
(out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
