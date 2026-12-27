"""Pre-treatment cells of GSE120575 -> data/cells.npz (log1p TPM, genes expressed in >= 1% of cells), data/meta.parquet, data/emb.npy (Geneformer)."""
import gzip
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import BertModel
from clinval_mini.safeio import load_plain
from clinval_mini.tokenize import build_gene_maps, rank_tokens

root = Path(__file__).resolve().parents[1]; raw = root / "data/raw"; e22 = root.parents[1] / "foundation-models" / "E2.2-finetune-vs-lora"
rows = [l.rstrip("\n").split("\t") for l in gzip.open(raw / "GSE120575_patient_ID_single_cells.txt.gz", "rt", encoding="latin-1") if l.startswith("Sample ") and not l.startswith("Sample name")]
meta = pd.DataFrame([{"title": r[1], "patient": r[4], "response": r[5], "therapy": r[6]} for r in rows]).set_index("title")
meta = meta[meta.patient.str.startswith("Pre_")]
# TPM file: header row = cell titles, second row = patient ids (not a gene), then genes x cells
path = raw / "GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz"
cells = gzip.open(path, "rt").readline().rstrip("\n").split("\t")[1:]
keep = [i for i, c in enumerate(cells) if c in meta.index]
names = [cells[i] for i in keep]
print(len(names), "pre-treatment cells", flush=True)
genes, blocks = [], []
idx = np.array(keep) + 1
with gzip.open(path, "rt") as f:
    f.readline(); f.readline()                       # header and patient-id rows
    buf, gbuf = [], []
    for line in f:
        p = line.rstrip("\n").split("\t")
        v = np.array([x or "0" for x in p[1:]], dtype=np.float32)
        if len(v) < idx.max(): continue
        v = v[np.array(keep)]
        if (v > 0).mean() >= 0.01: gbuf.append(p[0]); buf.append(np.log1p(v))
genes = gbuf; blocks = [np.stack(buf).T.astype(np.float32)]
X = np.concatenate(blocks, 1); genes = np.array(genes)
_, u = np.unique(genes, return_index=True); u = np.sort(u); X, genes = X[:, u], genes[u]    # drop duplicated symbols
print("matrix", X.shape, flush=True)
m = meta.loc[names].reset_index(); m.to_parquet(root / "data/meta.parquet")
np.savez_compressed(root / "data/cells.npz", X=X, genes=genes)
# Geneformer frozen embedding (TPM is depth-normalised already; rank_tokens divides by depth again, which is harmless)
GF = e22 / "data/geneformer/geneformer/gene_dictionaries_30m/"
tokd, med, n2e = (load_plain(GF / f) for f in ["token_dictionary_gc30M.pkl", "gene_median_dictionary_gc30M.pkl", "gene_name_id_dict_gc30M.pkl"])
import scipy.sparse as sp
cols, tok, mm = build_gene_maps(genes, n2e, tokd, med); print("genes with tokens", len(cols), flush=True)
T = rank_tokens(sp.csr_matrix(np.expm1(X)), cols, tok, mm, 512)
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
net = BertModel.from_pretrained(e22 / "data/geneformer/Geneformer-V1-10M", add_pooling_layer=False).to(dev).eval(); out = []
with torch.no_grad():
    for i in range(0, len(T), 128):
        t = torch.as_tensor(T[i:i + 128], dtype=torch.long).to(dev); a = (t != 0).long()
        h = net(input_ids=t, attention_mask=a).last_hidden_state; am = a.unsqueeze(-1).float(); out.append(((h * am).sum(1) / am.sum(1)).cpu().numpy())
np.save(root / "data/emb.npy", np.concatenate(out)); print("embedded", flush=True)
