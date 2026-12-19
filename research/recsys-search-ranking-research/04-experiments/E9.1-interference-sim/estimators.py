"""Estimators of the global effect (matches per user) from ONE split experiment.
Each returns (estimate, standard_error)."""
import numpy as np
from market import N_CITIES


def _diff_means(y, a):
    y1, y0 = y[a == 1], y[a == 0]
    return y1.mean() - y0.mean(), np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))


def customer_side(y, a):
    """Naive user-level A/B. Shares inventory between arms -> interference."""
    return _diff_means(y, a)


def listing_side(list_booked, list_arm, n_listings, n_users):
    """Naive listing-level A/B. Booking rate per listing, rescaled to per-user
    matches (all-treat total matches = rate * L; divide by U)."""
    est, se = _diff_means(list_booked.astype(float), list_arm)
    s = n_listings / n_users
    return est * s, se * s


def cuped(y, a, x):
    """CR with CUPED: subtract theta*(x - mean x). Removes variance explained by
    a pre-treatment covariate; does NOT remove interference bias."""
    theta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    return _diff_means(y - theta * (x - x.mean()), a)


def cluster(y, city_of_user, city_arm):
    """City-level randomization, pooled per-user estimate, ratio-estimator SE
    linearised over clusters."""
    a = city_arm[city_of_user]
    m1, m0 = y[a == 1].mean(), y[a == 0].mean()
    var = 0.0
    for arm, m in ((1, m1), (0, m0)):
        cs = np.where(city_arm == arm)[0]
        n = np.array([(city_of_user == c).sum() for c in cs])
        t = np.array([y[city_of_user == c].sum() for c in cs])
        resid = t - m * n
        var += len(cs) / (len(cs) - 1) * (resid ** 2).sum() / n.sum() ** 2
    return m1 - m0, np.sqrt(var)


def interleave_stat(credit):
    """Mean per-user credit: (treatment wins - control wins) per user."""
    return credit.mean(), credit.std(ddof=1) / np.sqrt(len(credit))
