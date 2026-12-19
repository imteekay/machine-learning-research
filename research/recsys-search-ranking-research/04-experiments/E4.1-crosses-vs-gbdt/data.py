"""Synthetic housing-search data with PLANTED user x item crosses.

Why synthetic: we need to know the ground truth. If the label depends on
|log_price - log_budget| (a user x item cross), we can ask which architecture
discovers it from raw features, and compare to a GBDT that is handed the cross.

Layout: rows are grouped into searches of K=10 candidates, groups are stored
contiguously and ordered by time, so a temporal split is just slicing groups.
"""
import numpy as np

K = 10  # candidates per search
FEATURES = ["log_budget", "pref_x", "pref_y",            # user side
            "log_price", "log_area", "beds", "dist_center", "loc_x", "loc_y",  # item side
            "noise1", "noise2"]                          # pure noise, should be ignored
GAP_FEATURES = ["gap", "dist_pref"]                      # the hand-made crosses for the GBDT bar
D = len(FEATURES)


def make_dataset(n_groups, strength, seed):
    """Returns X (n_groups*K, D) raw features, y (n_groups*K,) labels, gap features."""
    rng = np.random.RandomState(seed)
    t = np.repeat(np.linspace(0, 1, n_groups), K)           # time of each row (ordered groups)
    # --- user side, constant within a group ---
    # Budget drifts up with time: the temporal split is a real distribution shift for
    # models that rely on absolute price, but the GAP (price - budget) is shift-free.
    budget = np.repeat(13.0 + 0.4 * np.linspace(0, 1, n_groups) + 0.3 * rng.randn(n_groups), K)
    pref = np.repeat(rng.rand(n_groups, 2), K, axis=0)
    # --- item side: candidates retrieved around the user's budget ---
    log_price = budget + 0.4 * rng.randn(n_groups * K)
    log_area = 4.3 + 0.5 * (log_price - 13.0) + 0.25 * rng.randn(n_groups * K)
    beds = np.clip(np.round(2.5 + 2.0 * (log_area - 4.3) + 0.6 * rng.randn(n_groups * K)), 1, 5)
    loc = rng.rand(n_groups * K, 2)
    dist_center = np.hypot(loc[:, 0] - 0.5, loc[:, 1] - 0.5)
    noise = rng.randn(n_groups * K, 2)
    # --- the planted crosses (user x item) ---
    gap = log_price - budget                                  # price vs budget gap
    dist_pref = np.hypot(loc[:, 0] - pref[:, 0], loc[:, 1] - pref[:, 1])
    main = 0.4 * (log_area - 4.3) / 0.3 + 0.3 * (beds - 2.5) - 1.5 * dist_center
    cross = -4.0 * np.abs(gap) - 3.0 * dist_pref              # NOT polynomial on purpose
    logit = -1.5 + main + strength * (cross + 2.8)            # +2.8 keeps positive rate ~constant
    y = (rng.rand(n_groups * K) < 1 / (1 + np.exp(-logit))).astype(np.float64)
    X = np.column_stack([budget, pref, log_price, log_area, beds, dist_center, loc, noise])
    G = np.column_stack([gap, dist_pref])
    return X, y, G


def temporal_split(n_groups):
    """60/20/20 by time. Returns row slices (train, val, test)."""
    a, b = int(0.6 * n_groups), int(0.8 * n_groups)
    return slice(0, a * K), slice(a * K, b * K), slice(b * K, n_groups * K)


class Prep:
    """Fit on TRAIN only: standardization and quantile bucket edges."""

    def __init__(self, Xtr, n_buckets=16):
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
        self.edges = [np.quantile(Xtr[:, j], qs) for j in range(Xtr.shape[1])]
        self.n_buckets = n_buckets

    def dense(self, X):
        return (X - self.mu) / self.sd

    def buckets(self, X):
        # values outside the train range fall in the first/last bucket (clipping)
        return np.column_stack([np.searchsorted(self.edges[j], X[:, j]) for j in range(X.shape[1])])


def ndcg_at_k(scores, y, k=5):
    """Mean NDCG@k over groups that have >=1 positive (binary relevance)."""
    s, r = scores.reshape(-1, K), y.reshape(-1, K)
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (np.take_along_axis(r, order, 1) * disc).sum(1)
    ideal = (-np.sort(-r, axis=1))[:, :k]
    idcg = (ideal * disc).sum(1)
    keep = idcg > 0
    return float((dcg[keep] / idcg[keep]).mean())
