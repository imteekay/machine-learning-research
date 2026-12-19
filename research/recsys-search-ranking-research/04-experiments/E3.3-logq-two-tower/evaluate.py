"""Full-ranking evaluation plus popularity-bias diagnostics."""
import numpy as np


def evaluate(scores, d, train_idx, test_idx, K=20):
    """scores: (n_users, n_items) model scores. Train-seen items are excluded from ranking and
    test events on already-seen (user,item) pairs are dropped (we evaluate discovery)."""
    nu, ni = scores.shape
    ui, ii = d["ev_u"], d["ev_i"]
    seen = np.zeros((nu, ni), dtype=bool)
    seen[ui[train_idx], ii[train_idx]] = True
    cnt = np.bincount(ii[train_idx], minlength=ni).astype(float)
    head = cnt >= np.sort(cnt)[::-1][int(0.2 * ni) - 1]       # top 20% items by train count
    eu, ei = ui[test_idx], ii[test_idx]
    keep = ~seen[eu, ei]
    eu, ei = eu[keep], ei[keep]
    S = np.where(seen, -np.inf, scores)
    in_city_item = d["item_city"][None, :] == d["user_city"][:, None]
    out = {}

    def ranks(Sm, u, i):
        return 1 + (Sm[u] > Sm[u, i][:, None]).sum(axis=1)

    def rec_ndcg(r, mask=None):
        if mask is not None:
            r = r[mask]
        if len(r) == 0:
            return float("nan"), float("nan")
        hit = r <= K
        return hit.mean(), np.where(hit, 1.0 / np.log2(r + 1.0), 0.0).mean()

    r = ranks(S, eu, ei)
    out["recall"], out["ndcg"] = rec_ndcg(r)
    out["tail_recall"], _ = rec_ndcg(r, ~head[ei])
    out["head_recall"], _ = rec_ndcg(r, head[ei])
    Sc = np.where(in_city_item, S, -np.inf)                   # rank only among home-city items
    m = in_city_item[eu, ei]
    rc = ranks(Sc, eu, ei)
    out["incity_recall"], out["incity_ndcg"] = rec_ndcg(rc, m)
    top = np.argpartition(-S, K, axis=1)[:, :K]
    out["coverage"] = len(np.unique(top)) / float(ni)
    out["pop_lift"] = cnt[top].mean() / cnt.mean()
    out["n_eval_events"] = int(len(eu))
    return {k: float(v) for k, v in out.items()}
