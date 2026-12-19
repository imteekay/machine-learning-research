"""Tiny numpy neural nets with HAND-WRITTEN backprop (no autograd).

Every model has the same interface:
    forward(X, B) -> logits (n,)      X: standardized floats (n,D), B: bucket ids (n,D)
    backward(dlogit) -> fills self.G  (grads, same keys as self.P)
Gradients are checked against finite differences in test_gradients.py.
Row-vector convention: activations are (n, features), layer is  h @ W + b.
"""
import numpy as np


# ---------------------------------------------------------------- MLP block
class MLPBlock:
    """Stack of Dense layers with ReLU between them (last layer linear).
    WHY ReLU MLPs matter here: they are universal approximators but must LEARN
    multiplicative crosses (x_i * x_j) out of piecewise-linear pieces, which is
    sample-hungry. That is the weakness the cross layer attacks."""

    def __init__(self, P, G, name, sizes, rng):
        self.P, self.G, self.name, self.n = P, G, name, len(sizes) - 1
        for i in range(self.n):
            P["%s.W%d" % (name, i)] = rng.randn(sizes[i], sizes[i + 1]) * np.sqrt(2.0 / sizes[i])  # He init
            P["%s.b%d" % (name, i)] = np.zeros(sizes[i + 1])

    def forward(self, h):
        self.cache = []
        for i in range(self.n):
            self.cache.append(h)
            h = h @ self.P["%s.W%d" % (self.name, i)] + self.P["%s.b%d" % (self.name, i)]
            if i < self.n - 1:
                h = np.maximum(h, 0)
        return h

    def backward(self, g):
        for i in reversed(range(self.n)):
            if i < self.n - 1:
                g = g * (self.cache[i + 1] > 0)  # ReLU gate (cache[i+1] is post-ReLU input of next layer)
            hin = self.cache[i]
            self.G["%s.W%d" % (self.name, i)] = hin.T @ g
            self.G["%s.b%d" % (self.name, i)] = g.sum(0)
            g = g @ self.P["%s.W%d" % (self.name, i)].T
        return g


# ---------------------------------------------------------------- models
class LR:
    """Logistic regression: logit = x.w + b. Can only express additive effects."""
    name = "LR"

    def __init__(self, D, rng, **kw):
        self.P = {"w": np.zeros(D), "b": np.zeros(1)}
        self.G = {}

    def forward(self, X, B):
        self.X = X
        return X @ self.P["w"] + self.P["b"][0]

    def backward(self, g):
        self.G["w"] = self.X.T @ g
        self.G["b"] = np.array([g.sum()])


class MLP:
    name = "MLP"

    def __init__(self, D, rng, hidden=32, **kw):
        self.P, self.G = {}, {}
        self.net = MLPBlock(self.P, self.G, "mlp", [D, hidden, hidden, 1], rng)

    def forward(self, X, B):
        return self.net.forward(X)[:, 0]

    def backward(self, g):
        self.net.backward(g[:, None])


class BucketEmbed:
    """Numeric feature -> bucket id -> learned vector (a lookup table per feature).
    WHY: a bucket lookup gives each region of a number its OWN free parameters, so
    the downstream net sees a nonlinear, trivially separable encoding of price, area...
    Prevents the MLP from having to carve |gap| out of one raw standardized scalar."""

    def __init__(self, P, G, name, D, n_buckets, e, rng):
        self.P, self.G, self.name, self.D, self.e = P, G, name, D, e
        P[name] = rng.randn(D, n_buckets, e) * 0.1

    def forward(self, B):
        self.B = B
        return self.P[self.name][np.arange(self.D)[None, :], B]  # (n, D, e)

    def backward(self, g):  # g: (n, D, e)
        gE = np.zeros_like(self.P[self.name])
        np.add.at(gE, (np.broadcast_to(np.arange(self.D)[None, :], self.B.shape), self.B), g)
        self.G[self.name] = gE


class MLPBucket:
    """Control for 'are numeric embeddings alone enough?': MLP over bucket embeddings."""
    name = "MLP+bucket"

    def __init__(self, D, rng, hidden=32, n_buckets=16, emb=4, **kw):
        self.P, self.G = {}, {}
        self.emb = BucketEmbed(self.P, self.G, "E", D, n_buckets, emb, rng)
        self.net = MLPBlock(self.P, self.G, "mlp", [D * emb, hidden, hidden, 1], rng)

    def forward(self, X, B):
        e = self.emb.forward(B)
        self.shape = e.shape
        return self.net.forward(e.reshape(len(B), -1))[:, 0]

    def backward(self, g):
        ge = self.net.backward(g[:, None])
        self.emb.backward(ge.reshape(self.shape))


class DCN:
    """DCN-V2: cross layers then an MLP head (the 'stacked' structure).
    Cross layer:  x_{l+1} = x0 * (x_l W + b) + x_l
      - x0 * (...) is an ELEMENTWISE product with the ORIGINAL input: layer l
        contributes terms of polynomial degree l+1 in the inputs. One layer =
        all pairwise products x_i * x_j, directly, with learned weights.
      - + x_l is the residual: keeps lower degrees, easy to optimize.
    Low-rank:  W = U V^T (rank r) cuts parameters from d^2 to 2dr.
    Backward is derived by hand in cross_backward."""

    def __init__(self, D, rng, hidden=32, layers=2, rank=None, **kw):
        self.P, self.G = {}, {}
        self.rank, self.L = rank, layers
        self.name = "DCN-lowrank" if rank else "DCN-full"
        for l in range(layers):
            if rank:
                self.P["cU%d" % l] = rng.randn(D, rank) * 0.1
                self.P["cV%d" % l] = rng.randn(D, rank) * 0.1
            else:
                self.P["cW%d" % l] = rng.randn(D, D) * 0.1
            self.P["cb%d" % l] = np.zeros(D)
        self.head = MLPBlock(self.P, self.G, "head", [D, hidden, 1], rng)

    def forward(self, X, B):
        self.x0, self.xs, self.zs, self.ts = X, [X], [], []
        x = X
        for l in range(self.L):
            if self.rank:
                t = x @ self.P["cV%d" % l]
                z = t @ self.P["cU%d" % l].T + self.P["cb%d" % l]
                self.ts.append(t)
            else:
                z = x @ self.P["cW%d" % l] + self.P["cb%d" % l]
            self.zs.append(z)
            x = self.x0 * z + x
            self.xs.append(x)
        return self.head.forward(x)[:, 0]

    def backward(self, g):
        gx = self.head.backward(g[:, None])
        for l in reversed(range(self.L)):
            dz = gx * self.x0                        # d out / d z = x0
            xl = self.xs[l]
            self.G["cb%d" % l] = dz.sum(0)
            if self.rank:
                U, V, t = self.P["cU%d" % l], self.P["cV%d" % l], self.ts[l]
                self.G["cU%d" % l] = dz.T @ t
                dt = dz @ U
                self.G["cV%d" % l] = xl.T @ dt
                dxl = dt @ V.T
            else:
                W = self.P["cW%d" % l]
                self.G["cW%d" % l] = xl.T @ dz
                dxl = dz @ W.T
            gx = dxl + gx                            # residual path passes gradient straight through
            # (x0 is the network input, we do not need its gradient)


class DLRM:
    """DLRM-style: each field -> vector, then ALL pairwise dot products, then a top MLP.
    Fields: one bucket-embedding per numeric feature (as 'sparse' fields) plus a
    bottom-MLP vector of all dense features. Dot(v_i, v_j) is a rank-k bilinear cross
    between fields i and j: cheap and symmetric, but each pair gets ONE scalar."""

    def __init__(self, D, rng, hidden=32, n_buckets=16, emb=4, **kw):
        self.name = "DLRM"
        self.P, self.G = {}, {}
        self.k, self.F = emb, D + 1
        self.emb = BucketEmbed(self.P, self.G, "E", D, n_buckets, emb, rng)
        self.bottom = MLPBlock(self.P, self.G, "bot", [D, hidden, emb], rng)
        self.iu = np.triu_indices(self.F, k=1)
        self.top = MLPBlock(self.P, self.G, "top", [emb + len(self.iu[0]), hidden, 1], rng)

    def forward(self, X, B):
        bot = self.bottom.forward(X)                                 # (n,k)
        e = self.emb.forward(B)                                      # (n,D,k)
        self.V = np.concatenate([bot[:, None, :], e], axis=1)        # (n,F,k)
        M = np.einsum("nik,njk->nij", self.V, self.V)
        Z = M[:, self.iu[0], self.iu[1]]                             # (n,P) upper-triangle dots
        return self.top.forward(np.concatenate([bot, Z], axis=1))[:, 0]

    def backward(self, g):
        gin = self.top.backward(g[:, None])
        gbot, gZ = gin[:, :self.k], gin[:, self.k:]
        n = len(g)
        dM = np.zeros((n, self.F, self.F))
        dM[:, self.iu[0], self.iu[1]] = gZ
        dV = np.einsum("nij,njk->nik", dM + dM.transpose(0, 2, 1), self.V)  # d(v_i.v_j)/dv_i = v_j
        self.emb.backward(dV[:, 1:, :])
        self.bottom.backward(gbot + dV[:, 0, :])


# ---------------------------------------------------------------- training
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def loss_and_grad(model, X, B, y, l2):
    """Mean logistic loss + 0.5*l2*||weights||^2 ; fills model.G. Biases are not decayed."""
    z = model.forward(X, B)
    p = sigmoid(z)
    eps = 1e-12
    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    model.backward((p - y) / len(y))
    for k, v in model.P.items():
        if k not in ("b",) and not k.split(".")[-1].startswith("b") and not k.startswith("cb"):
            loss += 0.5 * l2 * np.sum(v * v)
            model.G[k] = model.G[k] + l2 * v
    return loss


def n_params(model):
    return int(sum(v.size for v in model.P.values()))


def fit(model, X, B, y, rng, lr=1e-2, l2=1e-5, epochs=15, batch=512):
    """Adam. Fixed epoch count (no early stopping) to keep arms comparable."""
    m = {k: np.zeros_like(v) for k, v in model.P.items()}
    s = {k: np.zeros_like(v) for k, v in model.P.items()}
    step, n = 0, len(y)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss_and_grad(model, X[idx], B[idx], y[idx], l2)
            step += 1
            for k in model.P:
                g = model.G[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                s[k] = 0.999 * s[k] + 0.001 * g * g
                mh, sh = m[k] / (1 - 0.9 ** step), s[k] / (1 - 0.999 ** step)
                model.P[k] -= lr * mh / (np.sqrt(sh) + 1e-8)
    return model


def predict(model, X, B):
    return model.forward(X, B)
