"""Synthetic marketplace: cities, Zipf-popular items, users with taste vectors, timed events."""
import numpy as np


def make_data(seed, n_cities=5, items_per_city=400, n_users=2000, n_events=80000,
              dim=8, beta=2.5, in_city=0.9):
    rng = np.random.RandomState(seed)
    n_items = n_cities * items_per_city
    item_city = np.repeat(np.arange(n_cities), items_per_city)
    attr = rng.randn(n_items, dim); attr /= np.linalg.norm(attr, axis=1, keepdims=True)
    # Zipf popularity (exponent 1) within each city; rank order shuffled so id carries no info
    pop = np.zeros(n_items)
    for c in range(n_cities):
        idx = np.where(item_city == c)[0]
        pop[idx] = 1.0 / (rng.permutation(len(idx)) + 1.0)
    user_city = rng.randint(0, n_cities, n_users)
    taste = rng.randn(n_users, dim); taste /= np.linalg.norm(taste, axis=1, keepdims=True)
    # every user's item distribution inside every city (affinity * popularity)
    aff = np.exp(beta * taste @ attr.T * np.sqrt(dim) / 2.0) * pop[None, :]   # (U, I)
    ev_u = rng.randint(0, n_users, n_events)
    other = (user_city[ev_u] + rng.randint(1, n_cities, n_events)) % n_cities
    ev_city = np.where(rng.rand(n_events) < in_city, user_city[ev_u], other)
    ev_i = np.zeros(n_events, dtype=int)
    for c in range(n_cities):
        cols = np.where(item_city == c)[0]
        rows = np.where(ev_city == c)[0]
        P = aff[np.ix_(ev_u[rows], cols)]
        P = P / P.sum(axis=1, keepdims=True)
        cum = P.cumsum(axis=1)
        pick = (rng.rand(len(rows), 1) > cum).sum(axis=1)
        ev_i[rows] = cols[np.minimum(pick, len(cols) - 1)]
    t = np.sort(rng.rand(n_events))   # events already in time order
    return dict(n_items=n_items, n_users=n_users, n_cities=n_cities, item_city=item_city,
                user_city=user_city, ev_u=ev_u, ev_i=ev_i, ev_t=t)
