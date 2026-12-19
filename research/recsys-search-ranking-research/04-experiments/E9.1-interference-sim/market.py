"""Tiny two-sided market simulator (tutorial style).

Mechanism being demonstrated: listings have capacity 1 and never come back.
So when a *treated* user books a listing, a *control* user can no longer get
it. The arms compete for the same inventory -> SUTVA is violated -> a naive
split experiment does not measure what happens if you ship to everyone.

Layout: world = fixed random draws (utilities, ranker noise, arrival order).
Given a world, a simulation is deterministic, so ALL-control vs ALL-treat is a
paired, noise-free-ish ground truth for that world (common random numbers).
"""
import numpy as np

K = 3                    # listings shown per user (page size)
SIGMA_C, SIGMA_T = 1.5, 0.3   # ranker noise: control is noisy, treatment is accurate
D = 4                    # latent dimension of preferences
N_CITIES = 24
REGIMES = {"demand": (60, 15), "supply": (8, 60), "tight": (8, 10)}  # "tight" added POST HOC (see README)   # (listings, users) per city, base


def make_world(rng, regime):
    """Draw cities, latent vectors, utilities, ranker noise, thresholds, order."""
    base_l, base_u = REGIMES[regime]
    # city sizes vary, so city-level randomization is genuinely noisy
    L = np.maximum(K + 1, np.round(base_l * rng.lognormal(0, 0.3, N_CITIES))).astype(int)
    U = np.maximum(2, np.round(base_u * rng.lognormal(0, 0.3, N_CITIES))).astype(int)
    user_city = np.repeat(np.arange(N_CITIES), U)
    list_city = np.repeat(np.arange(N_CITIES), L)
    nu, nl = len(user_city), len(list_city)
    p = rng.normal(size=(nu, D)); q = rng.normal(size=(nl, D))
    util = p @ q.T / np.sqrt(D)                 # true utility, std ~1 (full matrix; only own city used)
    eps = rng.normal(size=(nu, nl))             # ranker noise draws, shared by both arms (CRN)
    tau = rng.normal(0.8, 0.4, nu)              # user pickiness: books only if u > tau
    x_pre = tau + rng.normal(0, 0.3, nu)        # pre-period proxy for CUPED (unaffected by treatment)
    order = rng.permutation(nu)                 # arrival order; "round" = position // (nu/10)
    return dict(nu=nu, nl=nl, user_city=user_city, list_city=list_city, util=util,
                eps=eps, tau=tau, x_pre=x_pre, order=order,
                city_list_idx=[np.where(list_city == c)[0] for c in range(N_CITIES)])


def simulate(w, user_arm=None, list_arm=None, interleave=False):
    """Run one market. Arms are 0/1 arrays (1 = treatment ranker).

    user_arm: ranker noise depends on the USER (customer-side randomization).
    list_arm: ranker noise depends on the LISTING (listing-side randomization).
    interleave: team-draft page mixing both rankers for every user.
    Returns booked_by_user (listing id or -1), team credit per user (+1/-1/0).
    """
    avail = np.ones(w["nl"], bool)               # capacity 1, non-replenishing
    booked = -np.ones(w["nu"], int)
    credit = np.zeros(w["nu"])
    for i in w["order"]:
        cand = w["city_list_idx"][w["user_city"][i]]
        cand = cand[avail[cand]]
        if len(cand) == 0:
            continue
        u, e = w["util"][i, cand], w["eps"][i, cand]
        if interleave:
            shown, team = team_draft(u + SIGMA_C * e, u + SIGMA_T * e, w["_rng"])
        else:
            if list_arm is not None:
                sigma = np.where(list_arm[cand] == 1, SIGMA_T, SIGMA_C)
            else:
                sigma = SIGMA_T if user_arm[i] == 1 else SIGMA_C
            shown = np.argsort(-(u + sigma * e))[:K]
            team = None
        best = shown[np.argmax(u[shown])]        # user picks best TRUE utility on the page
        if u[best] > w["tau"][i]:
            booked[i] = cand[best]
            avail[cand[best]] = False
            if team is not None:
                credit[i] = team[list(shown).index(best)]
    return booked, credit


def team_draft(score_c, score_t, rng):
    """Team-draft interleaving (Chapelle et al.): teams alternate picking their
    highest-ranked not-yet-shown item; a coin flip decides who picks first each
    round. Credit goes to the team that contributed the clicked/booked item."""
    rank_c, rank_t = list(np.argsort(-score_c)), list(np.argsort(-score_t))
    shown, team = [], []
    while len(shown) < min(K, len(score_c)):
        order = [-1, 1] if rng.random() < 0.5 else [1, -1]   # -1 control, +1 treatment
        for t in order:
            if len(shown) >= min(K, len(score_c)):
                break
            r = rank_t if t == 1 else rank_c
            pick = next(x for x in r if x not in shown)
            shown.append(pick); team.append(t)
    return np.array(shown), team


def global_effect(w):
    """Ground truth for one world: matches per user, ALL-treat minus ALL-control."""
    ones, zeros = np.ones(w["nu"], int), np.zeros(w["nu"], int)
    m1 = (simulate(w, user_arm=ones)[0] >= 0).mean()
    m0 = (simulate(w, user_arm=zeros)[0] >= 0).mean()
    return m1 - m0
