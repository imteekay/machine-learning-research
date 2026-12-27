"""Frozen Geneformer V1-10M mean-pooled embeddings for the E2.2 train and test pools -> data/emb_*.npy, plus test expression."""
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from transformers import BertModel

root = Path(__file__).resolve().parents[1]; e22 = root.parents[1] / "foundation-models" / "E2.2-finetune-vs-lora" / "data"; e12 = root.parents[1] / "measurement-and-batch-effects" / "E1.2-curation-vs-size" / "data"
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
m = BertModel.from_pretrained(e22 / "geneformer/Geneformer-V1-10M", add_pooling_layer=False).to(dev).eval()

@torch.no_grad()
def embed(tok, bs=128):
    out = []
    for i in range(0, len(tok), bs):
        t = torch.as_tensor(tok[i:i + bs], dtype=torch.long).to(dev); a = (t != 0).long()
        h = m(input_ids=t, attention_mask=a).last_hidden_state; am = a.unsqueeze(-1).float()
        out.append(((h * am).sum(1) / am.sum(1)).cpu().numpy())
    return np.concatenate(out)

for name in ("train", "test"):
    z = np.load(e22 / f"{name}.npz")
    np.save(root / f"data/emb_{name}.npy", embed(z["tok"])); print(name, "done", flush=True)
# test-cell expression on the panel genes that have tokens
pz = np.load(e12 / "pool.npz", allow_pickle=True)
X = sp.csr_matrix((pz["data"], pz["indices"], pz["indptr"]), shape=tuple(pz["shape"]))
panel = np.load(e22 / "panel.npz"); cols = panel["cols"]; genes = np.array([str(g) for g in pz["genes"]])[cols]
te = np.load(e22 / "test.npz"); Xt = X[te["idx"]][:, cols].astype(np.float32)
sp.save_npz(root / "data/test_counts.npz", Xt.tocsr()); np.save(root / "data/genes.npy", genes)
np.savez(root / "data/test_meta.npz", y=te["y"], assay=te["assay"], donor=te["donor"])
print(Xt.shape, pd.Series(te["assay"]).value_counts().to_dict(), pd.Series(te["y"]).value_counts().to_dict())
