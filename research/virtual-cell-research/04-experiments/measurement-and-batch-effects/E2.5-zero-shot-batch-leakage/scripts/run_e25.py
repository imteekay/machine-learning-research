import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from transformers import BertConfig, BertModel
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "src"))
from batchleak_mini.core import pca_embedding, knn_indices, bio_score, batch_leak
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
e22 = root.parents[1] / "foundation-models" / "E2.2-finetune-vs-lora"; e12 = root.parents[1] / "measurement-and-batch-effects" / "E1.2-curation-vs-size" / "data"
out = root / "results/E2.5"; out.mkdir(parents=True, exist_ok=True)
MODEL = str(e22 / "data/geneformer/Geneformer-V1-10M")
z = np.load(e22 / "data/test.npz", allow_pickle=True)
tok, y, assay, donor, idx = z["tok"], z["y"].astype(str), z["assay"].astype(str), z["donor"].astype(str), z["idx"]
n = 1500 if a.quick else len(y); tok, y, assay, donor, idx = tok[:n], y[:n], assay[:n], donor[:n], idx[:n]
p = np.load(e12 / "pool.npz", allow_pickle=True)
X = sp.csr_matrix((p["data"], p["indices"], p["indptr"]), shape=tuple(p["shape"]))[idx]
logdepth = np.log1p(np.asarray(X.sum(1)).ravel()); X = X.toarray()
chem = np.where(np.char.find(assay, "5'") >= 0, "5prime", "3prime")
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

@torch.no_grad()
def embed(random_init, bs=128):
    torch.manual_seed(0)
    m = (BertModel(BertConfig.from_pretrained(MODEL), add_pooling_layer=False) if random_init else BertModel.from_pretrained(MODEL, add_pooling_layer=False)).to(dev).eval()
    o = []
    for i in range(0, len(tok), bs):
        t = torch.as_tensor(tok[i:i + bs], dtype=torch.long, device=dev); am = (t != 0).long()
        h = m(input_ids=t, attention_mask=am).last_hidden_state; w = am.unsqueeze(-1).float()
        o.append(((h * w).sum(1) / w.sum(1)).cpu().numpy())
    return np.concatenate(o)

cache = root / f"data/emb_{n}.npz"
if cache.exists(): E = dict(np.load(cache))
else:
    E = {"pca50": pca_embedding(X), "geneformer_frozen": embed(False), "geneformer_random_init": embed(True)}
    np.savez(cache, **E)
rng = np.random.default_rng(0)
rows = []
for name, M in E.items():
    nn = knn_indices(M)
    r = {"embedding": name, "bio_purity": bio_score(nn, y), "leak_assay": batch_leak(nn, y, assay), "leak_chem": batch_leak(nn, y, chem),
         "leak_assay_shuffled": batch_leak(nn, y, rng.permutation(assay))}
    Z = (M - M.mean(0)) / (M.std(0) + 1e-6)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-1, 4, 6)), Z, logdepth, cv=5)
    r["depth_r2"] = float(1 - ((logdepth - pred) ** 2).sum() / ((logdepth - logdepth.mean()) ** 2).sum())
    rows.append(r); print(r, flush=True)
df = pd.DataFrame(rows); df["leak_per_bio"] = df.leak_assay / df.bio_purity
# bootstrap CI over cells for the key contrasts (leak_assay: geneformer_frozen - pca50)
def stat(sub):
    res = {}
    for name, M in E.items():
        nn = knn_indices(M[sub]); res[name] = (bio_score(nn, y[sub]), batch_leak(nn, y[sub], assay[sub]))
    return res
bs = []
for k in range(5 if a.quick else 30):
    sub = np.random.default_rng(100 + k).choice(len(y), len(y), replace=True); sub = np.unique(sub); bs.append(stat(sub))
ci = {}
for name in E:
    for j, m in enumerate(["bio", "leak"]):
        v = np.array([b[name][j] for b in bs]); ci[f"{name}_{m}"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
d = np.array([b["geneformer_frozen"][1] - b["pca50"][1] for b in bs]); db = np.array([b["geneformer_frozen"][0] - b["pca50"][0] for b in bs])
res = {"n_cells": int(len(y)), "n_assays": int(len(set(assay))), "table": df.round(4).to_dict("records"), "bootstrap_ci95": ci,
       "leak_diff_frozen_minus_pca": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
       "bio_diff_frozen_minus_pca": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}
json.dump(res, open(out / ("quick.json" if a.quick else "confirmatory.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(4.5, 3.5))
for _, r in df.iterrows(): ax.scatter(r.bio_purity, r.leak_assay, s=60); ax.annotate(r.embedding, (r.bio_purity, r.leak_assay), fontsize=7)
ax.set_xlabel("cell-type kNN purity (higher better)"); ax.set_ylabel("within-type assay leakage (lower better)"); plt.tight_layout(); plt.savefig(out / "e25_bio_vs_leak.png", dpi=130)
print(json.dumps({k: res[k] for k in ["leak_diff_frozen_minus_pca", "bio_diff_frozen_minus_pca"]}))
