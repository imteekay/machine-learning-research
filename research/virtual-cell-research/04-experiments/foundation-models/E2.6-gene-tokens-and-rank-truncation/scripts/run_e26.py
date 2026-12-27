"""E2.6: rank-truncated cell sentences vs HVG+PCA (donor-level split), controls, and a tokenizer audit."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gene_tokens_mini import (cpm_log1p, top_k_sentences, shuffle_order, sentence_matrix, hvg_pca, svd_embed,
                              knn_predict, paired_bootstrap, multi_token_share)

root = Path(__file__).resolve().parents[1]; data, res = root / "data", root / "results"; res.mkdir(exist_ok=True)
quick = "--quick" in sys.argv
z = np.load(data / "pool.npz", allow_pickle=True)
X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])); genes = z["genes"]
obs = pd.read_parquet(data / "pool_obs.parquet")
if quick:
    keep = obs.groupby("split").sample(frac=0.15, random_state=0).index.sort_values(); X, obs = X[keep], obs.loc[keep].reset_index(drop=True)
tr, te = (obs.split == "train").to_numpy().copy(), (obs.split == "test").to_numpy().copy()
types_ok = set(obs[tr].label) & set(obs[te].label)
te &= obs.label.isin(types_ok).values
ytr, yte = obs.label.values[tr], obs.label.values[te]
print(f"train {tr.sum()} test {te.sum()} types {len(types_ok)} genes {X.shape[1]} test donors {obs[te].donor_id.nunique()}", flush=True)
N = cpm_log1p(X); Ntr, Nte = N[tr], N[te]; G = X.shape[1]
preds, emb_t = {}, {}

def run(name, Etr, Ete):
    preds[name] = knn_predict(Etr, ytr, Ete); print(name, round(float(np.mean(preds[name] == yte)), 3), flush=True)

t0 = time.time(); run("hvg_pca", *hvg_pca(Ntr, Nte))
Ks = (100, 300, 1000)
sents = {K: (top_k_sentences(Ntr, K), top_k_sentences(Nte, K)) for K in Ks}; print("sentences", round(time.time() - t0), flush=True)
for K in Ks:
    a, b = sents[K]
    run(f"rank_K{K}", *svd_embed(sentence_matrix(a, G), sentence_matrix(b, G)))
    run(f"set_K{K}", *svd_embed(sentence_matrix(a, G, False), sentence_matrix(b, G, False)))
a, b = sents[1000]
run("shuffled_rank_K1000", *svd_embed(sentence_matrix(shuffle_order(a), G), sentence_matrix(shuffle_order(b), G)))
rng = np.random.default_rng(0); panel = rng.choice(G, 1000, replace=False)
ra, rb = top_k_sentences(Ntr, 1000, panel), top_k_sentences(Nte, 1000, panel)
run("random_panel_K1000", *svd_embed(sentence_matrix(ra, G), sentence_matrix(rb, G)))
def depth(M): return np.c_[np.log1p(np.asarray(M.sum(1)).ravel()), np.log1p(np.asarray((M > 0).sum(1)).ravel())]
Xtr_, Xte_ = X[tr], X[te]; run("depth_only", depth(Xtr_), depth(Xte_))
out = dict(n_train=int(tr.sum()), n_test=int(te.sum()), n_types=len(types_ok), n_genes=int(G), quick=quick,
           accuracy={k: float(np.mean(v == yte)) for k, v in preds.items()})
out["f1"] = paired_bootstrap(yte, preds, "hvg_pca", n=200 if quick else 500)
d2 = paired_bootstrap(yte, {k: preds[k] for k in ("rank_K100", "rank_K300", "rank_K1000")}, "rank_K1000", n=200 if quick else 500)
out["k100_vs_k1000"] = d2["rank_K100"]; out["k300_vs_k1000"] = d2["rank_K300"]
out["ratio_k1000_to_pca"] = out["f1"]["rank_K1000"]["f1"] / out["f1"]["hvg_pca"]["f1"]
# tokenizer audit on the same symbol set
symbols = [g for g in dict.fromkeys(genes.tolist())]
tok = {}
class _TK:  # minimal wrapper so the `tokenizers` library works with multi_token_share (new tokenizer.json formats)
    def __init__(self, t): self.t = t
    def encode(self, s, add_special_tokens=False): return self.t.encode(s, add_special_tokens=add_special_tokens).ids
def load_tok(name):
    try:
        from transformers import AutoTokenizer; return AutoTokenizer.from_pretrained(name)
    except Exception:
        from huggingface_hub import hf_hub_download; from tokenizers import Tokenizer
        return _TK(Tokenizer.from_file(hf_hub_download(name, "tokenizer.json")))
for name in ["google/gemma-4-E4B", "google/gemma-3-4b-pt", "gpt2", "EleutherAI/pythia-160m"]:
    try:
        share, mean, n = multi_token_share(symbols, load_tok(name))
        tok[name] = dict(n_symbols=len(symbols), share_multi_token=share, mean_tokens=mean, p90_tokens=float(np.percentile(n, 90)))
        print(name, tok[name], flush=True)
    except Exception as e:
        tok[name] = dict(error=type(e).__name__ + ": " + str(e)[:120])
out["tokenizer_audit"] = tok
(res / ("e26_quick.json" if quick else "e26.json")).write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("accuracy", "ratio_k1000_to_pca", "k100_vs_k1000")}, indent=1))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
names = ["hvg_pca", "rank_K100", "rank_K300", "rank_K1000", "set_K1000", "shuffled_rank_K1000", "random_panel_K1000"]
f = [out["f1"][n]["f1"] for n in names]; ci = np.array([out["f1"][n]["f1_ci"] for n in names]).T
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar(range(len(names)), f, yerr=[np.array(f) - ci[0], ci[1] - np.array(f)], color="#4c78a8")
ax.axhline(0.95 * out["f1"]["hvg_pca"]["f1"], ls="--", c="k", lw=1); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right")
ax.set_ylabel("macro-F1 (held-out donors)"); ax.set_title("E2.6: lung annotation, dashed = 95% of HVG+PCA"); fig.tight_layout()
fig.savefig(res / ("e26_quick.png" if quick else "e26_f1.png"), dpi=130)
