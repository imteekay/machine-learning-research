"""Geneformer rank-value encoding on a gene panel: counts / depth, divided by the gene's pretraining median, ranked."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

GF = "data/geneformer/geneformer/gene_dictionaries_30m/"


def build_gene_maps(genes, name_to_ens, token, median):
    """Panel gene names -> (column indices kept, token ids, medians)."""
    cols, tok, med = [], [], []
    for j, g in enumerate(genes):
        e = name_to_ens.get(g)
        if e in token and e in median:
            cols.append(j); tok.append(int(token[e])); med.append(float(median[e]))
    return np.array(cols), np.array(tok), np.array(med)


def rank_tokens(X: sp.csr_matrix, cols, tok, med, length=512) -> np.ndarray:
    """Return cells x length token ids (0 = pad), genes ordered by depth-normalised, median-scaled expression."""
    X = X[:, cols].tocsr().astype(np.float32)
    depth = np.asarray(X.sum(1)).ravel().clip(1)
    out = np.zeros((X.shape[0], length), dtype=np.int32)
    for i in range(X.shape[0]):
        s, e = X.indptr[i], X.indptr[i + 1]
        v = X.data[s:e] / depth[i] * 1e4 / med[X.indices[s:e]]
        o = np.argsort(-v, kind="stable")[:length]
        t = tok[X.indices[s:e][o]]
        out[i, : len(t)] = t
    return out
