from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from .metrics import energy_distance, pair_scores
from .models import MODELS, predict
from .world import World


def splits(w: World, kind: str):
    """Yield (name, train pairs, test pairs). unseen_tf: leave one TF out. unseen_ctx: leave one context out."""
    pairs = w.pairs()
    if kind == "unseen_tf":
        for i, t in enumerate(w.tfs):
            te = [q for q in pairs if q[0] == i]; tr = [q for q in pairs if q[0] != i]
            if te: yield t, tr, te
    elif kind == "unseen_ctx":
        for j, c in enumerate(w.ctxs):
            te = [q for q in pairs if q[1] == j]; tr = [q for q in pairs if q[1] != j]
            if len(te) >= 3: yield c, tr, te
    else:
        raise ValueError(kind)


def ceiling(w: World, aux: dict, rng, pairs, k=50) -> dict:
    """Split-half reliability of the observed delta (how well the truth can agree with itself)."""
    Lp, cells = aux["Lp"], aux["cells"]; out = {}
    for i, j in pairs:
        ko, nt = cells[(w.tfs[i], w.ctxs[j])], cells[("NT", w.ctxs[j])]
        a, b = rng.permutation(len(ko)), rng.permutation(len(nt))
        da = Lp[ko[a[: len(a) // 2]]].mean(0) - Lp[nt[b[: len(b) // 2]]].mean(0)
        db = Lp[ko[a[len(a) // 2:]]].mean(0) - Lp[nt[b[len(b) // 2:]]].mean(0)
        idx = np.argsort(-np.abs(w.delta[i, j]))[:k]
        out[(i, j)] = float(np.corrcoef(da[idx], db[idx])[0, 1])
    return out


def run(w: World, aux: dict, kind: str, seed: int, models=MODELS, n_cells=150, with_edist=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Lp, cells = aux.get("Lp"), aux.get("cells")
    pca = PCA(30, random_state=0).fit(Lp[np.concatenate([v for (t, _), v in cells.items() if t == "NT"])]) if with_edist else None
    rows = []
    for name, tr, te in splits(w, kind):
        glob = np.mean([w.delta[i, j] for i, j in tr], 0)
        ctx_ref = {j: (np.mean([w.delta[a, b] for a, b in tr if b == j], 0) if any(b == j for _, b in tr) else glob) for _, j in te}
        for m in models:
            P = predict(w, tr, te, m)
            for (i, j), pr in zip(te, P):
                s = pair_scores(pr, w.delta[i, j], ctx_ref[j])
                if with_edist:
                    ko, nt = cells[(w.tfs[i], w.ctxs[j])], cells[("NT", w.ctxs[j])]
                    ko = rng.choice(ko, min(n_cells, len(ko)), replace=False); nt = rng.choice(nt, min(n_cells, len(nt)), replace=False)
                    X, Y = pca.transform(Lp[nt]), pca.transform(Lp[ko])
                    s["edist"] = energy_distance(X + pr @ pca.components_.T, Y); s["edist_nt"] = energy_distance(X, Y)
                rows.append({"split": kind, "fold": name, "tf": w.tfs[i], "ctx": w.ctxs[j], "celltype": w.ctx_celltype[j], "model": m,
                             "n_ko": int(w.n_cells[i, j]), **s})
    df = pd.DataFrame(rows)
    if with_edist:  # normalise by the median no-change distance so one tiny denominator cannot dominate (1 = no better than NT)
        df["rel_edist"] = df.edist / df.edist_nt.median()
    return df


def compare(df: pd.DataFrame, a: str, b: str, metric: str, by: str = "fold") -> dict:
    """Paired Wilcoxon of model a vs model b on per-fold mean metric (fold = the held-out TF or context). Lower is better for mae / rel_edist."""
    x = df[df.model == a].groupby(by)[metric].mean(); y = df[df.model == b].groupby(by)[metric].mean()
    d = (x - y).dropna(); lower = metric in ("mae", "rel_edist")
    p = stats.wilcoxon(d).pvalue if (d != 0).any() and len(d) >= 6 else np.nan
    boot = np.random.default_rng(0).choice(d.values, (2000, len(d))).mean(1)
    return {"metric": metric, "a": a, "b": b, "mean_diff": float(d.mean()), "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "a_better_frac": float((d < 0).mean() if lower else (d > 0).mean()), "p": float(p), "n": int(len(d))}
