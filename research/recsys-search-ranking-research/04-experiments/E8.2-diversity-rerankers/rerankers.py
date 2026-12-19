"""Re-rankers, written from scratch. Each takes ONE user's candidate set and returns K
positions (indices into the candidate arrays, in slate order).

Common inputs: r = estimated relevance logits (n,), S = similarity matrix in [0,1] (n,n).
"""
import numpy as np

from sim import C, K, sigmoid


def pointwise(r, K=K):
    """Top-K by estimated relevance. Optimal when items do not interact (no satiation)."""
    return list(np.argsort(-r)[:K])


def mmr(r, S, lam, K=K):
    """Maximal Marginal Relevance (Carbonell & Goldstein): at each step pick
    argmax lam*rel(i) - (1-lam)*max_{j in slate} sim(i,j).  lam=1 -> pointwise.
    rel is min-max scaled to [0,1] so it is commensurate with sim in [0,1]."""
    rel = (r - r.min()) / (r.max() - r.min() + 1e-12)
    sel, maxsim = [], np.zeros(len(r))
    for _ in range(K):
        score = lam * rel - (1 - lam) * maxsim
        score[sel] = -np.inf
        j = int(np.argmax(score))
        sel.append(j)
        maxsim = np.maximum(maxsim, S[j])
    return sel


def dpp_kernel(r, S, theta):
    """L = diag(q) S diag(q), q = exp(theta * z) with z standardised relevance.
    det(L_Y) = prod q_i^2 * det(S_Y): quality times diversity (volume spanned by the items).
    S=(1+cos)/2 is PSD, so L is PSD."""
    z = (r - r.mean()) / (r.std() + 1e-12)
    q = np.exp(theta * z)
    return q[:, None] * S * q[None, :]


def dpp_greedy(L, K=K, eps=1e-10):
    """Greedy MAP for a DPP with INCREMENTAL Cholesky (Chen et al. 2018, fast-greedy-dpp).
    Maintain for every candidate i: c_i (its Cholesky row so far) and d2_i = det gain
    det(L_{Y+i})/det(L_Y). Picking j: e_i = (L_ji - <c_j,c_i>)/d_j ; d2_i -= e_i^2.
    O(n K^2) total instead of recomputing determinants (O(n K^4))."""
    n = L.shape[0]
    cs = np.zeros((n, K))
    d2 = np.diag(L).copy()
    sel = []
    for t in range(K):
        j = int(np.argmax(d2))
        if d2[j] < eps:        # kernel rank exhausted: stop early
            break
        sel.append(j)
        e = (L[j] - cs[:, :t] @ cs[j, :t]) / np.sqrt(d2[j])
        cs[:, t] = e
        d2 = d2 - e ** 2
        d2[sel] = -np.inf
    if len(sel) < K:   # fill by remaining relevance-free order (rare)
        rest = [i for i in np.argsort(-np.diag(L)) if i not in sel]
        sel += rest[: K - len(sel)]
    return sel


def dpp(r, S, theta, K=K):
    return dpp_greedy(dpp_kernel(r, S, theta), K)


def calibrated(r, cat, target, w, K=K, alpha=0.01):
    """Steck-style calibrated greedy: maximise  sum p_hat(selected) - w * KL(target || q~)
    where q = category mix of the slate and q~ = (1-alpha) q + alpha target (smoothing keeps
    KL finite).  target = user's HISTORY category mix. Submodular-ish greedy, one item at a time."""
    p = sigmoid(r)
    counts, sel, tot = np.zeros(C), [], 0.0
    for _ in range(K):
        best, bj = -np.inf, -1
        for j in range(len(r)):
            if j in sel:
                continue
            c2 = counts.copy()
            c2[cat[j]] += 1
            q = (1 - alpha) * c2 / c2.sum() + alpha * target
            val = (tot + p[j]) - w * np.sum(target * np.log(target / q))
            if val > best:
                best, bj = val, j
        sel.append(bj)
        counts[cat[bj]] += 1
        tot += p[bj]
    return sel


def demand_balance(r, hot, m, K=K):
    """E8.1 demand-balancing multiplier: score = p_hat * m^hot  (m<1 down-weights hot items)."""
    return list(np.argsort(-(sigmoid(r) * np.where(hot, m, 1.0)))[:K])
