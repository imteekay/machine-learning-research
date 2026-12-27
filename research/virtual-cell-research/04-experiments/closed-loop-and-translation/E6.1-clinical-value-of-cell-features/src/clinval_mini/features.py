"""Patient-level feature builders. Anything learned from cells (PCA, k-means) is fitted on training patients only."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

IFNG = ["IDO1", "CXCL10", "CXCL9", "HLA-DRA", "STAT1", "IFNG"]       # Ayers et al. 6-gene IFN-gamma signature


class Cohort:
    def __init__(self, X, genes, emb, patient, therapy, response):
        self.X, self.genes, self.emb = X, np.asarray(genes), emb
        self.patient = np.asarray(patient); self.pts = sorted(set(patient))
        self.cell_idx = {p: np.where(self.patient == p)[0] for p in self.pts}
        self.y = np.array([int(response[self.cell_idx[p][0]] == "Responder") for p in self.pts])
        th = np.array([therapy[self.cell_idx[p][0]] for p in self.pts]); self.therapy = th
        self.clin = np.stack([(th == t).astype(float) for t in sorted(set(th))], 1)
        self.pseudo = np.stack([X[self.cell_idx[p]].mean(0) for p in self.pts])
        self.emb_mean = np.stack([emb[self.cell_idx[p]].mean(0) for p in self.pts])
        gi = {g: i for i, g in enumerate(self.genes)}
        self.ifng = self.pseudo[:, [gi[g] for g in IFNG if g in gi]].mean(1, keepdims=True)
        self.hvg = np.argsort(-self.pseudo.var(0))[:2000]


def build(c: Cohort, tr: np.ndarray, te: np.ndarray, name: str, seed: int = 0):
    """Return (F_train, F_test) for feature set `name`; tr, te are patient indices."""
    if name == "clinical": return c.clin[tr], c.clin[te]
    if name == "ifng": return c.ifng[tr], c.ifng[te]
    if name == "bulk_expr":
        pca = PCA(5, random_state=seed).fit(c.pseudo[tr][:, c.hvg]); return pca.transform(c.pseudo[tr][:, c.hvg]), pca.transform(c.pseudo[te][:, c.hvg])
    if name in ("composition", "composition+clinical"):
        cells = np.concatenate([c.cell_idx[c.pts[i]] for i in tr])
        pca = PCA(20, random_state=seed).fit(c.X[cells][:, c.hvg]); km = KMeans(8, n_init=3, random_state=seed).fit(pca.transform(c.X[cells][:, c.hvg]))
        frac = lambda idx: np.stack([np.bincount(km.predict(pca.transform(c.X[c.cell_idx[c.pts[i]]][:, c.hvg])), minlength=8) / len(c.cell_idx[c.pts[i]]) for i in idx])
        a, b = frac(tr), frac(te)
        if name.endswith("clinical"): a, b = np.c_[a, c.clin[tr]], np.c_[b, c.clin[te]]
        return a, b
    if name in ("scfm", "scfm+clinical"):
        pca = PCA(5, random_state=seed).fit(c.emb_mean[tr]); a, b = pca.transform(c.emb_mean[tr]), pca.transform(c.emb_mean[te])
        if name.endswith("clinical"): a, b = np.c_[a, c.clin[tr]], np.c_[b, c.clin[te]]
        return a, b
    raise ValueError(name)


FEATURE_SETS = ("clinical", "ifng", "bulk_expr", "composition", "scfm", "composition+clinical", "scfm+clinical")
