"""Rank-truncated cell sentences and the probes used in E2.6."""
import numpy as np, scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier

__all__ = ["cpm_log1p", "top_k_sentences", "sentence_matrix", "shuffle_order", "hvg_pca", "svd_embed",
           "knn_predict", "macro_f1", "paired_bootstrap", "multi_token_share"]


def cpm_log1p(X, target=1e4):
    """Library-size normalise to `target` and log1p (sparse in, sparse out)."""
    X = sp.csr_matrix(X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel(); tot[tot == 0] = 1
    X = sp.diags(target / tot) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def top_k_sentences(X, K, allowed=None):
    """Per cell: gene indices of the K highest-expressed genes, highest first (ties by gene index).
    Cells with fewer than K expressed genes get shorter sentences (padded with -1). `allowed` restricts the gene set."""
    X = sp.csr_matrix(X)
    out = np.full((X.shape[0], K), -1, dtype=np.int32)
    mask = None if allowed is None else np.zeros(X.shape[1], bool)
    if mask is not None: mask[allowed] = True
    for i in range(X.shape[0]):
        s, e = X.indptr[i], X.indptr[i + 1]
        idx, val = X.indices[s:e], X.data[s:e]
        if mask is not None:
            m = mask[idx]; idx, val = idx[m], val[m]
        order = np.lexsort((idx, -val))[:K]
        out[i, : len(order)] = idx[order]
    return out


def shuffle_order(sent, seed=0):
    """Same gene set per cell, random order: removes rank information, keeps set membership."""
    rng = np.random.default_rng(seed); out = sent.copy()
    for i in range(out.shape[0]):
        n = int((out[i] >= 0).sum()); out[i, :n] = out[i, :n][rng.permutation(n)]
    return out


def sentence_matrix(sent, n_genes, weighted=True):
    """Sparse cells x genes matrix: weight 1 - rank/K (linear decay) or 1 (set membership)."""
    n, K = sent.shape
    r, c = np.nonzero(sent >= 0)
    w = (1.0 - c / K) if weighted else np.ones(len(r))
    return sp.csr_matrix((w.astype(np.float32), (r, sent[r, c])), shape=(n, n_genes))


def hvg_pca(Xtr, Xte, n_hvg=2000, n_comp=50, seed=0):
    """HVG by variance of log-normalised expression on train; PCA fit on train."""
    mean = np.asarray(Xtr.mean(0)).ravel(); sq = np.asarray(Xtr.multiply(Xtr).mean(0)).ravel()
    hv = np.argsort(-(sq - mean ** 2))[:n_hvg]
    A, B = Xtr[:, hv].toarray(), Xte[:, hv].toarray()
    mu, sd = A.mean(0), A.std(0) + 1e-6
    p = PCA(n_comp, random_state=seed).fit((A - mu) / sd)
    return p.transform((A - mu) / sd), p.transform((B - mu) / sd)


def svd_embed(Mtr, Mte, n_comp=50, seed=0):
    s = TruncatedSVD(n_comp, random_state=seed).fit(Mtr)
    return s.transform(Mtr), s.transform(Mte)


def knn_predict(Etr, ytr, Ete, k=15):
    """Cosine kNN majority vote on L2-normalised embeddings."""
    def nrm(E): return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return KNeighborsClassifier(k, metric="euclidean", n_jobs=-1).fit(nrm(Etr), ytr).predict(nrm(Ete))


def macro_f1(y, p): return f1_score(y, p, average="macro")


def paired_bootstrap(y, preds, ref, n=500, seed=0):
    """Bootstrap cells; return {name: (mean, lo, hi)} of macro-F1 and of the paired difference to `ref`."""
    rng = np.random.default_rng(seed); N = len(y); names = list(preds)
    draws = {k: [] for k in names}
    for _ in range(n):
        ix = rng.integers(0, N, N)
        for k in names: draws[k].append(macro_f1(y[ix], preds[k][ix]))
    d = {k: np.array(v) for k, v in draws.items()}
    out = {}
    for k in names:
        diff = d[k] - d[ref]
        out[k] = dict(f1=macro_f1(y, preds[k]), f1_ci=(float(np.percentile(d[k], 2.5)), float(np.percentile(d[k], 97.5))),
                      diff_vs_ref=float(macro_f1(y, preds[k]) - macro_f1(y, preds[ref])),
                      diff_ci=(float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))))
    return out


def multi_token_share(symbols, tokenizer):
    """Fraction of symbols that split into >= 2 tokens, and the mean token count."""
    n = [len(tokenizer.encode(s, add_special_tokens=False)) for s in symbols]
    n = np.array(n); return float((n >= 2).mean()), float(n.mean()), n
