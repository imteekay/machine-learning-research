"""Priors, ladder splits, a ridge-on-residual model and delta metrics for E4.7."""
import numpy as np, pandas as pd

__all__ = ["make_deltas", "morgan_embedding", "make_split", "build_priors", "features", "fit_ridge", "predict_ridge",
           "pearson_rows", "gene_sets", "systema_center", "boot_ci", "RUNGS"]
RUNGS = ["pair", "drug", "moa", "cell"]


def make_deltas(X, units, min_cells=30):
    """One row per (drug, cell line): cell-weighted mean over its 5 uM samples minus the cell line's DMSO mean."""
    u = units.reset_index(drop=True).copy(); u["i"] = np.arange(len(u))
    ctrl_u = u[u.is_ctrl]; ctrl = {}
    for c, g in ctrl_u.groupby("cell_line"):
        w = g.n_cells.values.astype(float); ctrl[c] = (X[g.i.values] * w[:, None]).sum(0) / w.sum()
    t = u[(~u.is_ctrl) & (u.n_cells >= min_cells) & u.cell_line.isin(ctrl)]
    rows, meta = [], []
    for (d, c), g in t.groupby(["drug", "cell_line"]):
        w = g.n_cells.values.astype(float); rows.append((X[g.i.values] * w[:, None]).sum(0) / w.sum() - ctrl[c])
        meta.append((d, c, int(w.sum())))
    meta = pd.DataFrame(meta, columns=["drug", "cell_line", "n_cells"])
    return np.array(rows, np.float32), meta, ctrl


def morgan_embedding(smiles, n_bits=2048, dim=64, seed=0):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*"); gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    F = np.zeros((len(smiles), n_bits), np.float32); ok = np.zeros(len(smiles), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            arr = np.zeros(n_bits); DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), arr); F[i] = arr; ok[i] = True
    U, S, Vt = np.linalg.svd(F - F.mean(0), full_matrices=False)
    return (U[:, :dim] * S[:dim]).astype(np.float32), ok


def make_split(rung, meta, moa_of, seed, frac=0.2):
    """Boolean test mask over delta rows. pair: random units; drug: random drugs; moa: whole known mechanism classes; cell: random lines."""
    rng = np.random.default_rng(seed); n = len(meta)
    if rung == "pair":
        return rng.random(n) < frac
    if rung == "drug":
        d = np.array(sorted(meta.drug.unique())); t = set(rng.choice(d, int(round(frac * len(d))), replace=False)); return meta.drug.isin(t).values
    if rung == "moa":
        drugs = meta.drug.unique(); cls = pd.Series({d: moa_of.get(d, "unclear") for d in drugs}); known = cls[cls != "unclear"]
        order = rng.permutation(sorted(known.unique())); target = frac * len(drugs); picked, count = [], 0
        for c in order:
            if count >= target: break
            picked.append(c); count += int((known == c).sum())
        t = set(known[known.isin(picked)].index); return meta.drug.isin(t).values
    if rung == "cell":
        c = np.array(sorted(meta.cell_line.unique())); t = set(rng.choice(c, int(round(frac * len(c))), replace=False)); return meta.cell_line.isin(t).values
    raise ValueError(rung)


def build_priors(Y, meta, tr, rung):
    """Mean-shift prior for every row from training rows only. Leave-one-out for training rows so no row sees itself.
    pair / cell rungs (drug seen): mean over training cell lines of that drug. drug / moa rungs (drug unseen): mean over training drugs in that cell line.
    Falls back to the global training mean when the group is empty."""
    key = "drug" if rung in ("pair", "cell") else "cell_line"
    glob_sum, glob_n = Y[tr].sum(0), int(tr.sum()); P = np.zeros_like(Y)
    s = {}; cnt = {}
    for k, idx in meta[tr].groupby(key).indices.items():
        rows = np.nonzero(tr)[0][idx]; s[k] = Y[rows].sum(0); cnt[k] = len(rows)
    for i in range(len(Y)):
        k = meta[key].iat[i]
        ssum, n = (s[k], cnt[k]) if k in s else (np.zeros(Y.shape[1]), 0)
        if tr[i]: ssum, n = ssum - Y[i], n - 1
        if n > 0: P[i] = ssum / n
        else:
            g, m = (glob_sum - Y[i], glob_n - 1) if tr[i] else (glob_sum, glob_n); P[i] = g / max(m, 1)
    return P


def features(drug_emb, cell_emb, meta, d_index, c_index):
    D = drug_emb[meta.drug.map(d_index).values]; C = cell_emb[meta.cell_line.map(c_index).values]
    inter = (D[:, :, None] * C[:, None, :16]).reshape(len(D), -1) if False else (D[:, :32, None] * C[:, None, :8]).reshape(len(D), -1)
    return np.hstack([D, C, inter]).astype(np.float32)


def fit_ridge(F, Y, groups, alphas=(1, 10, 100, 1e3, 1e4, 1e5), seed=0):
    """Ridge with alpha chosen on a group-held-out validation split of the training rows (groups = drug or cell line)."""
    mu, sd = F.mean(0), F.std(0) + 1e-6; Z = (F - mu) / sd; ym = Y.mean(0)
    rng = np.random.default_rng(seed); ug = np.unique(groups); val = np.isin(groups, rng.choice(ug, max(1, len(ug) // 5), replace=False))
    def solve(A, B, a): return np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ (B - B.mean(0)))
    best, ba = None, alphas[0]
    for a in alphas:
        W = solve(Z[~val], Y[~val], a); err = ((Z[val] @ W + Y[~val].mean(0) - Y[val]) ** 2).mean()
        if best is None or err < best: best, ba = err, a
    return dict(mu=mu, sd=sd, W=solve(Z, Y, ba), b=ym, alpha=ba)


def predict_ridge(m, F): return ((F - m["mu"]) / m["sd"]) @ m["W"] + m["b"]


def pearson_rows(A, B, cols=None):
    if cols is not None: A, B = A[:, cols], B[:, cols]
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)


def gene_sets(Y, tr, k=50):
    """Primary set: top-k genes by variance of delta across training rows (fixed from training data)."""
    return np.argsort(-Y[tr].var(0))[:k]


def systema_center(Y, meta, tr, rung):
    """Per-row generic response to subtract (Systema-style): mean delta of training rows of the same cell line if the line is seen, else the global training mean."""
    seen = rung in ("pair", "drug", "moa"); G = Y[tr].mean(0); out = np.tile(G, (len(Y), 1))
    if seen:
        for c, idx in meta[tr].groupby("cell_line").indices.items():
            rows = np.nonzero(tr)[0][idx]; m = meta.cell_line.values == c; out[m] = Y[rows].mean(0)
    return out


def boot_ci(v, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v); b = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), b
