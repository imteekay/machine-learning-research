from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def lognorm(X: sp.csr_matrix) -> np.ndarray:
    n = np.asarray(X.sum(1)).ravel().clip(1)
    return np.log1p(X.multiply(1e4 / n[:, None]).toarray()).astype(np.float32)


def qc_mask(X: sp.csr_matrix, min_genes=500, min_counts=1000) -> np.ndarray:
    return (np.diff(X.indptr) >= min_genes) & (np.asarray(X.sum(1)).ravel() >= min_counts)


class Annotator:
    """HVG(2000 by variance) -> scale -> PCA(50) -> classifier; everything fit on the training corpus only."""

    def __init__(self, kind="lr", n_hvg=2000, n_pc=50, seed=0):
        self.kind, self.n_hvg, self.n_pc, self.seed = kind, n_hvg, n_pc, seed

    def _prep(self, L):
        return np.clip((L[:, self.hvg] - self.mu) / self.sd, -10, 10)

    def fit(self, X, y):
        L = lognorm(X)
        self.hvg = np.argsort(-L.var(0))[: self.n_hvg]
        self.mu = L[:, self.hvg].mean(0); self.sd = L[:, self.hvg].std(0) + 1e-6
        Z = self._prep(L)
        self.pca = PCA(self.n_pc, random_state=self.seed).fit(Z)
        F = self.pca.transform(Z)
        self.f_sd = F.std(0)
        F = F / self.f_sd
        self.clf = (LogisticRegression(max_iter=300, C=1.0) if self.kind == "lr"
                    else MLPClassifier((128,), early_stopping=True, max_iter=60, random_state=self.seed)).fit(F, y)
        return self

    def predict(self, X):
        return self.clf.predict(self.pca.transform(self._prep(lognorm(X))) / self.f_sd)
