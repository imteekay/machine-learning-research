"""E1.2: learning curves for A_het, A_qc and B_uniform corpora; macro-F1 on unseen donors."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from curation_mini.sampling import add_labels, make_pools, sample_capped, V3
from curation_mini.models import Annotator, qc_mask

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
root = Path(__file__).resolve().parents[1]; out = root / "results"; out.mkdir(exist_ok=True)
z = np.load(root / "data/pool.npz"); X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
po = pd.read_parquet(root / "data/pool_obs.parquet")
A, V, T = make_pools(add_labels(pd.read_parquet(root / "data/obs.parquet")))
src = pd.concat([A.assign(src="A"), V.assign(src="V"), T.assign(src="T")]).set_index("soma_joinid").src
po["src"] = po.soma_joinid.map(src).values
po["qc"] = qc_mask(X)
print(po.groupby("src").size().to_dict(), "QC pass", po.groupby("src").qc.mean().round(3).to_dict(), flush=True)
te = po.src == "T"; Xte, yte = X[np.where(te)[0]], po.label[te].values
te_o = po[te]
sizes = [2000, 8000] if a.quick else [2000, 8000, 32000]
seeds = [0] if a.quick else [0, 1, 2]
kinds = ["lr"] if a.quick else ["lr", "mlp"]
rows, preds = [], {}
for seed in seeds:
    for n in sizes + [64000]:
        for corpus in ["A_het", "A_qc", "B_uniform"]:
            if n == 64000 and corpus != "A_het": continue
            if corpus == "A_het": pool = po[po.src == "A"]
            elif corpus == "A_qc": pool = po[(po.src == "A") & po.qc]
            else: pool = po[po.src.isin(["A", "V"]) & (po.assay == V3) & po.qc]
            s = sample_capped(pool.assign(dataset_id=pool.dataset_id), n, 300, 0.25, 100 + seed) if len(pool) > n else pool
            idx = s.index.values
            for kind in kinds:
                m = Annotator(kind, seed=seed).fit(X[idx], po.label.values[idx])
                p = m.predict(Xte)
                r = {"seed": seed, "corpus": corpus, "n_req": n, "n": len(idx), "model": kind,
                     "f1_all": f1_score(yte, p, average="macro"),
                     "f1_v3": f1_score(yte[(te_o.assay == V3).values], p[(te_o.assay == V3).values], average="macro"),
                     "f1_nonv3": f1_score(yte[(te_o.assay != V3).values], p[(te_o.assay != V3).values], average="macro"),
                     "n_chem": s.assay.nunique(), "n_ds": s.dataset_id.nunique()}
                rows.append(r); preds[(seed, corpus, n, kind)] = p
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
df = pd.DataFrame(rows); df.to_csv(out / "learning_curves.csv", index=False)
g = df.groupby(["corpus", "n_req", "model"])[["n", "f1_all", "f1_v3", "f1_nonv3"]].mean().round(3)
print(g.to_string()); g.to_csv(out / "summary.csv")
# primary criterion + donor bootstrap on the lr models
res = {}
donors = te_o.donor.values; ud = np.unique(donors); rng = np.random.default_rng(0)
dix = {d: np.where(donors == d)[0] for d in ud}
def f1b(p, ii): return f1_score(yte[ii], p[ii], average="macro")
n_small = 8000
for kind in kinds:
    d = []
    for seed in seeds:
        pb, pa = preds[(seed, "B_uniform", n_small, kind)], preds[(seed, "A_het", 4 * n_small, kind)]
        pa_eq = preds[(seed, "A_het", n_small, kind)]
        d.append((f1b(pb, np.arange(len(yte))) - f1b(pa, np.arange(len(yte))), f1b(pb, np.arange(len(yte))) - f1b(pa_eq, np.arange(len(yte)))))
    d = np.array(d)
    boots = []
    pb, pa = preds[(seeds[0], "B_uniform", n_small, kind)], preds[(seeds[0], "A_het", 4 * n_small, kind)]
    for _ in range(200):
        ii = np.concatenate([dix[x] for x in rng.choice(ud, len(ud))])
        boots.append(f1b(pb, ii) - f1b(pa, ii))
    res[kind] = {"B8k_minus_A32k": float(d[:, 0].mean()), "B8k_minus_A8k": float(d[:, 1].mean()),
                 "boot95_B8k_minus_A32k_seed0": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
res["H_holds"] = bool(all(v["B8k_minus_A32k"] >= -0.01 and v["B8k_minus_A8k"] >= 0 for k, v in res.items()))
(out / "criterion.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
