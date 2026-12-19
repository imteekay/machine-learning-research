"""Runs one policy through one pre-drawn World and records metrics."""
import numpy as np
from world import World, capped_value
from policies import make

NEW_AGE = 10          # an impression is on a "new" listing if the listing is <= 10 rounds old
GOOD_P = 0.18         # a listing is "good" if its mean click prob over the users it could have met >= this
DETECT_IMPS = 2       # "detected" = listing gets >= 2 of the round's 10 impressions (>= 20% of traffic)


def run_one(world, policy_name, params=None, delay=0, seed=0):
    T, U, K = world.T, world.U, world.K
    rng = np.random.RandomState(seed + 777)           # policy's own RNG, independent of the world
    pol = make(policy_name, K, params) if policy_name != 'oracle' else None
    queue = []                                        # delayed feedback: (ready_round, slots, uids, X, Z, r)
    value = np.zeros(T); regret = np.zeros(T); imp = np.zeros((T, K)); newconv = 0.0; allconv = 0.0
    for t in range(T):
        if pol is not None:
            if t == 0:
                for k in range(K): pol.reset_slot(k, world.Z[0, k])
            else:
                for k in np.where(world.UID[t] != world.UID[t - 1])[0]:
                    pol.reset_slot(k, world.Z[t, k])          # retired -> brand-new listing (cold start)
            ready = [q for q in queue if q[0] <= t]; queue = [q for q in queue if q[0] > t]
            for _, sl, ids, Xq, Zq, rq in ready:
                ok = world.UID[t][sl] == ids                  # drop feedback for listings that already retired
                if ok.any(): pol.update(sl[ok], Xq[ok], Zq[ok], rq[ok])
        X, Zt, P = world.X[t], world.Z[t], world.P[t]
        arms = P.argmax(1) if pol is None else pol.select(X, Zt, rng)
        p_chosen = P[np.arange(U), arms]
        r = (world.UR[t] < p_chosen).astype(float)
        regret[t] = (P.max(1) - p_chosen).sum()
        conv = np.zeros(K); np.add.at(conv, arms, r)
        value[t] = capped_value(conv)
        np.add.at(imp[t], arms, 1.0)
        isnew = world.AGE[t][arms] <= NEW_AGE
        newconv += r[isnew].sum(); allconv += r.sum()
        if pol is not None:
            queue.append((t + 1 + delay, arms.copy(), world.UID[t][arms].copy(), X.copy(), Zt[arms].copy(), r))
    out = {'value': float(value.sum()), 'regret': float(regret.sum()),
           'new_share': float(newconv / max(allconv, 1.0)),
           'new_imp_share': float(sum(imp[t][world.AGE[t] <= NEW_AGE].sum() for t in range(T)) / (T * U))}
    out.update(detection(world, imp))
    out['_cum_regret'] = np.cumsum(regret)
    return out


def detection(world, imp):
    """Time-to-detect GOOD new listings: rounds from birth until the listing gets >= DETECT_IMPS impressions in a round.
    Censored at the end of its life (counted as its lifetime, flagged undetected)."""
    T, K = world.T, world.K
    times, det = [], []
    for k in range(K):
        t = 0
        while t < T:
            uid = world.UID[t, k]; e = t
            while e < T and world.UID[e, k] == uid: e += 1
            born_in_run = t > 0 and world.dynamic
            if born_in_run and e - t >= 5 and world.P[t:e, :, k].mean() >= GOOD_P:
                hit = np.where(imp[t:e, k] >= DETECT_IMPS)[0]
                times.append(hit[0] if len(hit) else e - t); det.append(len(hit) > 0)
            t = e
    return {'ttd': float(np.mean(times)) if times else float('nan'),
            'detected_frac': float(np.mean(det)) if det else float('nan'),
            'n_good_new': len(times)}
