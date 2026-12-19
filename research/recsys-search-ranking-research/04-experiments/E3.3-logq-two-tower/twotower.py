"""Two-tower retriever with in-batch softmax + logQ, all gradients written by hand (numpy).

Tutorial map
  Tower        : ids -> (ID emb + city emb) -> linear head -> L2 normalise
  loss_and_grad: in-batch softmax with temperature, optional logQ, accidental-hit mask
  Adam         : plain optimiser over a dict of parameters
"""
import numpy as np


class Tower(object):
    """One tower. Why each piece exists:
    - ID embedding: lets the model memorise per-user / per-item taste (collaborative signal).
    - city embedding: shared feature so unseen/rare ids still carry coarse location info.
    - linear head: mixes the summed embedding into the shared 'retrieval space'.
    - L2 normalisation: score becomes cosine; with temperature it bounds logits and stops the model
      from encoding popularity in embedding norm (it must use direction instead).
    """

    def __init__(self, n_ids, n_cities, d, rng, dtype=np.float64):
        self.p = {
            "E": (rng.standard_normal((n_ids, d)) * 0.1).astype(dtype),
            "C": (rng.standard_normal((n_cities, d)) * 0.1).astype(dtype),
            "W": (rng.standard_normal((d, d)) / np.sqrt(d)).astype(dtype),
        }

    def forward(self, ids, cities):
        x = self.p["E"][ids] + self.p["C"][cities]      # (B,d) summed features
        h = x @ self.p["W"]                              # (B,d) linear head
        nrm = np.linalg.norm(h, axis=1, keepdims=True) + 1e-12
        n = h / nrm                                      # unit vectors
        return n, (ids, cities, x, h, n, nrm)

    def backward(self, dn, cache):
        """dn = dLoss/d(normalised output). Returns gradient dict for this tower."""
        ids, cities, x, h, n, nrm = cache
        # Jacobian of x/|x|: (I - n n^T)/|x|, applied to dn. Removes the radial component of dn.
        dh = (dn - n * np.sum(dn * n, axis=1, keepdims=True)) / nrm
        dW = x.T @ dh
        dx = dh @ self.p["W"].T
        dE = np.zeros_like(self.p["E"])
        dC = np.zeros_like(self.p["C"])
        np.add.at(dE, ids, dx)       # several rows can share an id: scatter-ADD, not assign
        np.add.at(dC, cities, dx)
        return {"E": dE, "C": dC, "W": dW}


def loss_and_grad(U, V, item_ids, logq, tau):
    """In-batch softmax. Row i = user i, its positive is column i (the item it interacted with).

    logits_ij = <u_i, v_j>/tau - logq_j        (logq=None -> no correction)
    Why logQ: item j shows up as a column with probability q_j (popular items far more often), so
    it is penalised as a negative in proportion to q_j. Subtracting log q_j from the logit makes
    the softmax an estimate of the full-catalogue softmax (Yi 2019, Eq. 4).
    Accidental hits: if item_j == item_i for j != i, column j is really a positive; mask it out
    (otherwise popular items are pushed away from users who like them).
    Returns loss, dU, dV (grads wrt normalised embeddings).
    """
    B = U.shape[0]
    S = U @ V.T / tau
    if logq is not None:
        S = S - logq[None, :]
    hit = (item_ids[:, None] == item_ids[None, :]) & ~np.eye(B, dtype=bool)
    S = np.where(hit, -1e30, S)
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(B), np.arange(B)] + 1e-300))
    G = P.copy()
    G[np.arange(B), np.arange(B)] -= 1.0       # softmax-CE gradient wrt logits: P - onehot
    G /= B                                      # masked cells have P=0 so contribute nothing
    dU = G @ V / tau                            # logq is a constant wrt the parameters
    dV = G.T @ U / tau
    return loss, dU, dV


class Adam(object):
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


class StreamingFreq(object):
    """Yi 2019 Alg. 1: estimate item sampling probability from a stream, no vocabulary needed.
    A[h]: last step at which a (hashed) item was seen. B[h]: moving average of the gap between hits.
    A frequent item has a small gap, so p ~ 1/gap. Here a 'step' is one batch, so per-draw
    probability is 1/(batch_size * gap). Collisions in the hash table inflate frequency."""

    def __init__(self, n_items, batch_size, H=4096, a=0.05):
        self.H, self.a, self.bs = H, a, batch_size
        self.hash = (np.arange(n_items) * 2654435761 % (2 ** 32)) % H
        self.A = np.zeros(H)
        self.B = np.full(H, float(n_items) / batch_size)   # prior: uniform items
        self.t = 0

    def update_and_get(self, item_ids):
        self.t += 1
        hs = np.unique(self.hash[item_ids])
        self.B[hs] = (1 - self.a) * self.B[hs] + self.a * (self.t - self.A[hs])
        self.A[hs] = self.t
        return np.log(1.0 / (self.bs * self.B[self.hash[item_ids]]))
