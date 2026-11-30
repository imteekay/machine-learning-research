"""Pseudobulk 'world': delta[tf, ctx] = mean(KO) - mean(NT) in a (cell type x day) context, plus embeddings."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA


@dataclass
class World:
    tfs: list[str]
    ctxs: list[str]
    delta: np.ndarray                 # (n_tf, n_ctx, n_gene), NaN where the pair is unobserved
    n_cells: np.ndarray               # (n_tf, n_ctx) KO cells per pair
    p: np.ndarray                     # (n_tf, dp) perturbation embedding (NT co-expression of the TF)
    c_rna: np.ndarray                 # (n_ctx, d) context embedding from NT RNA
    c_atac: np.ndarray                # (n_ctx, d) context embedding from NT ATAC
    ctx_celltype: list[str] = field(default_factory=list)
    genes: list[str] = field(default_factory=list)

    def pairs(self) -> list[tuple[int, int]]:
        return [(i, j) for i in range(len(self.tfs)) for j in range(len(self.ctxs)) if not np.isnan(self.delta[i, j]).any()]


def lognorm(G: sp.csr_matrix) -> sp.csr_matrix:
    depth = np.asarray(G.sum(1)).ravel() + 1
    L = sp.diags(1e4 / depth) @ G.astype(np.float32)
    L = L.tocsr(); L.data = np.log1p(L.data)
    return L


def _z(M, d):
    M = M - M.mean(0)
    k = min(d, M.shape[0] - 1, M.shape[1])
    U = PCA(k, random_state=0).fit_transform(M)
    return U / (U.std() + 1e-9)


def build_world(G, A, obs: pd.DataFrame, genes: np.ndarray, n_panel=500, min_ko=15, min_nt=30, d_ctx=6, d_pert=8) -> tuple[World, dict]:
    """G: cells x genes counts (csr); A: cells x peaks binary (csr); obs has target, annotation_simplified, Timepoint."""
    L = lognorm(G)
    tgt = obs.target.to_numpy().astype(str)
    ctx = (obs.annotation_simplified.astype(str) + "|" + obs.Timepoint.astype(str)).to_numpy()
    nt = tgt == "NT"
    var = np.asarray(L[nt].power(2).mean(0)).ravel() - np.asarray(L[nt].mean(0)).ravel() ** 2
    # panel = highest-variance genes in NT cells, excluding nothing else (independent of the knockouts' effects)
    panel = np.sort(np.argsort(-var)[:n_panel])
    Lp = L[:, panel].toarray().astype(np.float32)
    tfs = sorted(set(tgt) - {"NT"})
    nt_n = pd.Series(ctx[nt]).value_counts()
    ctxs = sorted(c for c in nt_n.index if nt_n[c] >= min_nt and sum(((tgt == t) & (ctx == c)).sum() >= min_ko for t in tfs) >= 5)
    delta = np.full((len(tfs), len(ctxs), len(panel)), np.nan, dtype=np.float32)
    ncell = np.zeros((len(tfs), len(ctxs)), dtype=int)
    cells = {}
    for j, c in enumerate(ctxs):
        m_nt = np.where(nt & (ctx == c))[0]
        mu_nt = Lp[m_nt].mean(0)
        cells[("NT", c)] = m_nt
        for i, t in enumerate(tfs):
            m = np.where((tgt == t) & (ctx == c))[0]
            ncell[i, j] = len(m)
            cells[(t, c)] = m
            if len(m) >= min_ko:
                delta[i, j] = Lp[m].mean(0) - mu_nt
    # context embeddings from NT cells only (what is available at prediction time)
    rna = np.stack([Lp[cells[("NT", c)]].mean(0) for c in ctxs])
    ntA = A[np.where(nt)[0]]
    keep = np.where(np.asarray(ntA.mean(0)).ravel() > 0.02)[0]
    atac = np.stack([np.asarray(A[cells[("NT", c)]][:, keep].mean(0)).ravel() for c in ctxs])
    # perturbation embedding: correlation of the TF's own mRNA with the panel across NT cells (observational prior)
    gname = list(genes)
    P = []
    for t in tfs:
        k = gname.index(t) if t in gname else None
        if k is None:
            P.append(np.zeros(len(panel))); continue
        x = np.asarray(L[:, k].todense()).ravel()[nt]; Y = Lp[nt]
        x = (x - x.mean()) / (x.std() + 1e-9); Yz = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
        P.append(Yz.T @ x / len(x))
    w = World(tfs, ctxs, delta, ncell, _z(np.stack(P), d_pert), _z(rna, d_ctx), _z(atac, d_ctx),
              [c.split("|")[0] for c in ctxs], list(np.asarray(genes)[panel]))
    return w, {"Lp": Lp, "cells": cells}
