"""Screen-level hit scoring for E6.7 (program score, hit calling, precision@k, enrichment, Tanimoto kNN)."""
import numpy as np

__all__ = ["PROGRAM", "program_columns", "program_score", "hit_threshold", "screen_precision", "hit_rate_curve", "enrichment", "morgan_bits", "tanimoto_knn_scores"]
PROGRAM = ["HLA-A", "HLA-B", "HLA-C", "HLA-E", "B2M", "TAPBP", "CALR", "PDIA3", "CANX"]


def program_columns(genes, program=PROGRAM):
    g = {x: i for i, x in enumerate(genes)}; return np.array([g[x] for x in program if x in g])


def program_score(D, cols): return D[:, cols].mean(1)


def hit_threshold(train_scores, q=0.9): return max(float(np.quantile(train_scores, q)), 0.0)


def screen_precision(pred, truth_hit, k=20, rng=None):
    """Rank candidates by predicted score (ties broken at random), return (hits in top-k / k, base rate). None if fewer than k candidates."""
    n = len(pred)
    if n < k: return None
    rng = rng or np.random.default_rng(0); order = np.lexsort((rng.random(n), -np.asarray(pred)))[:k]
    return float(truth_hit[order].mean()), float(truth_hit.mean())


def hit_rate_curve(pred, truth_hit, ks, rng=None):
    n = len(pred); rng = rng or np.random.default_rng(0); order = np.lexsort((rng.random(n), -np.asarray(pred)))
    c = np.cumsum(truth_hit[order]); return np.array([c[min(k, n) - 1] / min(k, n) for k in ks])


def enrichment(precisions, bases, n_boot=1000, seed=0):
    """Ratio of mean precision to mean base rate over screens (lines), with a bootstrap CI over screens."""
    p, b = np.asarray(precisions), np.asarray(bases); rng = np.random.default_rng(seed)
    est = p.mean() / max(b.mean(), 1e-12); bs = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(p), len(p)); bs.append(p[ix].mean() / max(b[ix].mean(), 1e-12))
    return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def morgan_bits(smiles, n_bits=2048):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*"); gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits); F = np.zeros((len(smiles), n_bits), bool)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            a = np.zeros(n_bits); DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a); F[i] = a > 0
    return F


def tanimoto_knn_scores(Fte, Ftr, str_scores, k=5):
    """Mean score of the k most Tanimoto-similar training drugs, for each test drug."""
    A, B = Fte.astype(np.float32), Ftr.astype(np.float32); inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter; S = inter / np.maximum(union, 1)
    nn = np.argsort(-S, axis=1)[:, :k]; return str_scores[nn].mean(1)
