"""Bandit policies, all from scratch (numpy only).

Common interface (K slots, U users per round, per-slot state arrays so everything is vectorised):
    select(X[U,DX], Z[K,DZ], rng) -> arms[U]
    update(slots[N], X[N,DX], Z[N,DZ], r[N])      # called when (possibly delayed) feedback arrives
    reset_slot(k, z)                              # slot k now holds a brand-new listing (cold start)

Non-contextual policies (Greedy, EpsGreedy, UCB1, TS) summarise each listing by successes s_k and
trials n_k and IGNORE user features.  LinUCB uses user/listing features.
"""
import numpy as np
from world import DX, DZ

PRIOR_A, PRIOR_B = 1.0, 9.0   # Beta(1,9): prior mean 0.10 ~ a realistic base click rate


class Base(object):
    name = 'base'
    def __init__(self, K):
        self.K = K
        self.s = np.zeros(K)
        self.n = np.zeros(K)
    def reset_slot(self, k, z):
        self.s[k] = 0.0
        self.n[k] = 0.0
    def update(self, slots, X, Z, r):
        np.add.at(self.s, slots, r)
        np.add.at(self.n, slots, 1.0)
    def post_mean(self):
        return (self.s + PRIOR_A) / (self.n + PRIOR_A + PRIOR_B)


class Random(Base):
    name = 'random'
    def select(self, X, Z, rng):
        return rng.randint(0, self.K, size=len(X))


class Greedy(Base):
    """EXPLOIT-ONLY: always pick the highest posterior mean.  Exploration happens only by accident:
    a new listing starts at the prior mean 0.10, so it gets tried if incumbents look worse than that."""
    name = 'greedy'
    def select(self, X, Z, rng):
        v = self.post_mean()[None, :] + 1e-9 * rng.rand(len(X), self.K)   # random tie-break
        return v.argmax(1)


class EpsGreedy(Base):
    """With prob eps pick a uniformly random listing, else exploit.  Exploration is blind (undirected)."""
    name = 'eps'
    def __init__(self, K, eps=0.1):
        Base.__init__(self, K); self.eps = eps
    def select(self, X, Z, rng):
        a = (self.post_mean()[None, :] + 1e-9 * rng.rand(len(X), self.K)).argmax(1)
        explore = rng.rand(len(X)) < self.eps
        a[explore] = rng.randint(0, self.K, size=explore.sum())
        return a


class UCB1(Base):
    """Optimism in the face of uncertainty: mean + c*sqrt(2 ln N / n).  Untried listings get +inf
    (so every new listing is tried), ties broken randomly per user.  Deterministic given the state,
    which is exactly why it suffers under batched/delayed feedback (all users pile on the same arm)."""
    name = 'ucb1'
    def __init__(self, K, c=1.0):
        Base.__init__(self, K); self.c = c; self.N = 0.0
    def update(self, slots, X, Z, r):
        Base.update(self, slots, X, Z, r); self.N += len(slots)
    def select(self, X, Z, rng):
        n = np.maximum(self.n, 1.0)
        mean = self.s / n
        bonus = self.c * np.sqrt(2.0 * np.log(max(self.N, 2.0)) / n)
        v = mean + bonus
        v = np.where(self.n == 0, 1e9, v)
        return (v[None, :] + 1e-9 * rng.rand(len(X), self.K)).argmax(1)


class TS(Base):
    """Thompson sampling, Beta-Bernoulli: draw one plausible CTR per listing (per user) from the
    posterior and play the argmax.  Randomised => users in a batch naturally diversify; exploration
    shrinks automatically as the posterior concentrates."""
    name = 'ts'
    def select(self, X, Z, rng):
        a = self.s + PRIOR_A
        b = self.n - self.s + PRIOR_B
        draws = rng.beta(a[None, :], b[None, :], size=(len(X), self.K))
        return draws.argmax(1)


class TSPrior(TS):
    """TS with a CONTENT-BASED COLD-START PRIOR (DropoutNet-style idea, much simplified): regress the
    observed CTR of all listings seen so far (including retired) on listing features; a new listing
    starts with Beta(m*n0, (1-m)*n0) where m is the regression's prediction.  Failure prevented: the new
    listing's first impressions are not wasted discovering that it is 'a typical listing'."""
    name = 'ts_prior'
    def __init__(self, K, n0=10.0):
        TS.__init__(self, K); self.n0 = n0
        self.zs = np.zeros((K, DZ)); self.m = np.full(K, 0.1)
        self.hist = []        # (z, s, n) of retired listings
        self.coef = None
    def reset_slot(self, k, z):
        if self.n[k] > 0:
            self.hist.append((self.zs[k].copy(), self.s[k], self.n[k]))
        TS.reset_slot(self, k, z)
        self.zs[k] = z
        self._fit()
        self.m[k] = self._predict(z)
    def _fit(self):
        rows = list(self.hist) + [(self.zs[k], self.s[k], self.n[k]) for k in range(self.K) if self.n[k] > 0]
        if len(rows) < 8:
            self.coef = None; return
        Zm = np.array([np.r_[1.0, r[0]] for r in rows]); y = np.array([r[1] / r[2] for r in rows])
        w = np.array([r[2] for r in rows])
        A = Zm.T.dot(Zm * w[:, None]) + 1.0 * np.eye(DZ + 1)      # weighted ridge
        self.coef = np.linalg.solve(A, Zm.T.dot(w * y))
    def _predict(self, z):
        if self.coef is None:
            return 0.1
        return float(np.clip(np.r_[1.0, z].dot(self.coef), 0.02, 0.5))
    def select(self, X, Z, rng):
        a = self.s + self.m * self.n0
        b = self.n - self.s + (1 - self.m) * self.n0
        return rng.beta(a[None, :], b[None, :], size=(len(X), self.K)).argmax(1)


def _xt(X):
    """User features with a bias term prepended: [1, x]."""
    return np.concatenate([np.ones((len(X), 1)), X], axis=1)


class LinUCBDisjoint(object):
    """LinUCB with DISJOINT models (Li et al. 2010): each listing has its own ridge regression
    theta_k on the user context.  Score = x.theta_k + alpha*sqrt(x^T A_k^-1 x).  Cold start is
    handled only by the optimism bonus: a new listing shares nothing with the others."""
    name = 'linucb_dis'
    def __init__(self, K, alpha=0.3):
        self.K, self.alpha, self.d = K, alpha, DX + 1
        self.A = np.tile(np.eye(self.d), (K, 1, 1)); self.b = np.zeros((K, self.d))
    def reset_slot(self, k, z):
        self.A[k] = np.eye(self.d); self.b[k] = 0.0
    def update(self, slots, X, Z, r):
        xt = _xt(X)
        np.add.at(self.A, slots, xt[:, :, None] * xt[:, None, :])
        np.add.at(self.b, slots, r[:, None] * xt)
    def scores(self, X, Z):
        xt = _xt(X); Ainv = np.linalg.inv(self.A)
        theta = np.einsum('kde,ke->kd', Ainv, self.b)
        mean = xt.dot(theta.T)                                           # (U,K)
        var = np.einsum('ud,kde,ue->uk', xt, Ainv, xt)
        return mean + self.alpha * np.sqrt(np.maximum(var, 0))
    def select(self, X, Z, rng):
        return (self.scores(X, Z) + 1e-9 * rng.rand(len(X), self.K)).argmax(1)


def shared_features(X, Z):
    """Shared feature vector for (user, listing): [z, vec(x z^T)] -> shape (U,K,DZ+DX*DZ)."""
    U, K = len(X), len(Z)
    inter = np.einsum('ud,ke->ukde', X, Z).reshape(U, K, DX * DZ)
    return np.concatenate([np.broadcast_to(Z[None], (U, K, DZ)), inter], axis=2)


class LinUCBHybrid(object):
    """LinUCB with HYBRID features (Li et al. Algorithm 2): mean = z.beta + x.theta_k where beta is
    SHARED across all listings (learns 'what kind of listing converts' from features -> transfers to a
    brand-new listing immediately) and theta_k is per-listing (idiosyncratic quality).  Uncertainty
    combines both parts.  Per-listing statistics (A,B,b,Zs,cz) are sums, so the shared part is the
    Schur complement  A0 = I + sum_k (Zs_k - B_k^T A_k^-1 B_k).  When a listing retires its
    contribution is folded into (A0acc,b0acc): the shared model keeps what retired listings taught."""
    name = 'linucb_hyb'
    def __init__(self, K, alpha=0.3):
        self.K, self.alpha = K, alpha
        self.d, self.k = DX + 1, DZ + DX * DZ
        self.A0acc = np.zeros((self.k, self.k)); self.b0acc = np.zeros(self.k)
        self.A = np.tile(np.eye(self.d), (K, 1, 1)); self.B = np.zeros((K, self.d, self.k))
        self.bv = np.zeros((K, self.d)); self.Zs = np.zeros((K, self.k, self.k)); self.cz = np.zeros((K, self.k))
    def _contrib(self, Ainv):
        BtAi = np.einsum('kde,kdf->kef', self.B, Ainv)                    # B^T A^-1   (K,k,d)
        C = self.Zs - np.einsum('kef,kfg->keg', BtAi, self.B)
        e = self.cz - np.einsum('kef,kf->ke', BtAi, self.bv)
        return C, e
    def reset_slot(self, k, z):
        Ainv = np.linalg.inv(self.A[k:k + 1])
        sub = LinUCBHybrid.__new__(LinUCBHybrid)
        sub.B, sub.Zs, sub.cz, sub.bv = self.B[k:k + 1], self.Zs[k:k + 1], self.cz[k:k + 1], self.bv[k:k + 1]
        C, e = LinUCBHybrid._contrib(sub, Ainv)
        self.A0acc += C[0]; self.b0acc += e[0]                            # keep what it taught
        self.A[k] = np.eye(self.d); self.B[k] = 0; self.bv[k] = 0; self.Zs[k] = 0; self.cz[k] = 0
    def update(self, slots, X, Z, r):
        xt = _xt(X)
        zz = np.concatenate([Z, np.einsum('nd,ne->nde', X, Z).reshape(len(X), -1)], axis=1)   # features of each (user, shown listing) pair; Z is per-observation here
        np.add.at(self.A, slots, xt[:, :, None] * xt[:, None, :])
        np.add.at(self.B, slots, xt[:, :, None] * zz[:, None, :])
        np.add.at(self.bv, slots, r[:, None] * xt)
        np.add.at(self.Zs, slots, zz[:, :, None] * zz[:, None, :])
        np.add.at(self.cz, slots, r[:, None] * zz)
    def solve_shared(self):
        Ainv = np.linalg.inv(self.A)
        C, e = self._contrib(Ainv)
        A0 = np.eye(self.k) + self.A0acc + C.sum(0)
        b0 = self.b0acc + e.sum(0)
        A0inv = np.linalg.inv(A0)
        return Ainv, A0inv, A0inv.dot(b0)
    def scores(self, X, Z):
        xt = _xt(X); zz = shared_features(X, Z)
        Ainv, A0inv, beta = self.solve_shared()
        theta = np.einsum('kde,ke->kd', Ainv, self.bv - np.einsum('kdf,f->kd', self.B, beta))
        mean = zz.dot(beta) + np.einsum('ud,kd->uk', xt, theta)
        AiB = np.einsum('kde,kef->kdf', Ainv, self.B)                     # A^-1 B  (K,d,k)
        u = np.einsum('ud,kdf->ukf', xt, AiB)                             # x^T A^-1 B  (U,K,k)
        s = (np.einsum('ukp,pq,ukq->uk', zz, A0inv, zz)
             - 2 * np.einsum('ukp,pq,ukq->uk', zz, A0inv, u)
             + np.einsum('ud,kde,ue->uk', xt, Ainv, xt)
             + np.einsum('ukp,pq,ukq->uk', u, A0inv, u))
        return mean + self.alpha * np.sqrt(np.maximum(s, 0))
    def select(self, X, Z, rng):
        return (self.scores(X, Z) + 1e-9 * rng.rand(len(X), self.K)).argmax(1)


def make(name, K, params=None):
    p = params or {}
    return {
        'random': lambda: Random(K), 'greedy': lambda: Greedy(K),
        'eps': lambda: EpsGreedy(K, p.get('eps', 0.1)), 'ucb1': lambda: UCB1(K, p.get('c', 1.0)),
        'ts': lambda: TS(K), 'ts_prior': lambda: TSPrior(K),
        'linucb_dis': lambda: LinUCBDisjoint(K, p.get('alpha', 0.3)),
        'linucb_hyb': lambda: LinUCBHybrid(K, p.get('alpha', 0.3)),
    }[name]()
