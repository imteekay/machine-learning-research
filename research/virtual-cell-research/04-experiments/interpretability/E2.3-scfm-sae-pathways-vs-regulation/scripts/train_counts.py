"""Train-pool expression on the same panel genes (for the expression-PCA and expression-SAE controls)."""
from pathlib import Path
import numpy as np, scipy.sparse as sp
root = Path(__file__).resolve().parents[1]; e22 = root.parents[1] / "foundation-models" / "E2.2-finetune-vs-lora" / "data"; e12 = root.parents[1] / "measurement-and-batch-effects" / "E1.2-curation-vs-size" / "data"
pz = np.load(e12 / "pool.npz", allow_pickle=True)
X = sp.csr_matrix((pz["data"], pz["indices"], pz["indptr"]), shape=tuple(pz["shape"]))
cols = np.load(e22 / "panel.npz")["cols"]; tr = np.load(e22 / "train.npz")
sp.save_npz(root / "data/train_counts.npz", X[tr["idx"]][:, cols].astype(np.float32).tocsr()); print("ok")
