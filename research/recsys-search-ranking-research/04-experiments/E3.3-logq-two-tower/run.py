"""Entry point. python run.py --quick   (smoke, ~20 s)   |   python run.py   (full, 5 seeds)"""
import argparse, json, time, sys
import numpy as np
from synth_data import make_data
from twotower import Tower, loss_and_grad, Adam, StreamingFreq
from evaluate import evaluate

ARMS = [  # name, correction, batching
    ("none/random", "none", "random"), ("global/random", "global", "random"),
    ("stream/random", "stream", "random"), ("none/grouped", "none", "grouped"),
    ("global/grouped", "global", "grouped"), ("cond/grouped", "cond", "grouped"),
    ("stream/grouped", "stream", "grouped")]
TAUS = [0.1, 0.2, 0.5]
BS, EPOCHS, DIM, LR = 256, 8, 16, 0.01


def make_batches(rng, users_city, idx, batching):
    """Return list of index arrays. grouped = each batch holds one home city of users only."""
    if batching == "random":
        p = rng.permutation(idx)
        return [p[i:i + BS] for i in range(0, len(p) - BS + 1, BS)]
    out = []
    for c in np.unique(users_city[idx]):
        p = rng.permutation(idx[users_city[idx] == c])
        out += [p[i:i + BS] for i in range(0, len(p) - BS + 1, BS)]
    return [out[i] for i in rng.permutation(len(out))]


def train_eval(d, train_idx, eval_idx, corr, batching, tau, seed, epochs=EPOCHS, K=20):
    rng = np.random.RandomState(seed + 1000)
    ni, nu, nc = d["n_items"], d["n_users"], d["n_cities"]
    ut, it = Tower(nu, nc, DIM, rng), Tower(ni, nc, DIM, rng)   # same init across arms (same seed)
    opt_u, opt_i = Adam(ut.p, LR), Adam(it.p, LR)
    ui, ii, uc = d["ev_u"], d["ev_i"], d["user_city"]
    # frequencies come from TRAIN events only
    cnt = np.bincount(ii[train_idx], minlength=ni).astype(float)
    logq_glob = np.log(cnt / cnt.sum() + 1e-9)
    ccnt = np.zeros((nc, ni))
    np.add.at(ccnt, (uc[ui[train_idx]], ii[train_idx]), 1.0)
    logq_cond = np.log((ccnt + 1.0) / (ccnt.sum(axis=1, keepdims=True) + ni))   # smoothed
    stream = StreamingFreq(ni, BS)
    brng = np.random.RandomState(seed + 2000)
    for ep in range(epochs):
        for b in make_batches(brng, uc[ui], train_idx, batching):
            u, i = ui[b], ii[b]
            if corr == "none":
                lq = None
            elif corr == "global":
                lq = logq_glob[i]
            elif corr == "cond":
                lq = logq_cond[uc[u[0]]][i]        # all users in a grouped batch share a city
            else:
                lq = stream.update_and_get(i)
            U, cu_ = ut.forward(u, uc[u]); V, ci_ = it.forward(i, d["item_city"][i])
            _, dU, dV = loss_and_grad(U, V, i, lq, tau)
            opt_u.step(ut.p, ut.backward(dU, cu_)); opt_i.step(it.p, it.backward(dV, ci_))
    Un, _ = ut.forward(np.arange(nu), uc)
    Vn, _ = it.forward(np.arange(ni), d["item_city"])
    return evaluate(Un @ Vn.T, d, train_idx, eval_idx, K)


def baselines(d, train_idx, test_idx):
    ni, nu = d["n_items"], d["n_users"]
    cnt = np.bincount(d["ev_i"][train_idx], minlength=ni).astype(float)
    g = np.tile(cnt, (nu, 1))
    cc = np.where(d["item_city"][None, :] == d["user_city"][:, None], cnt[None, :], 0.0) + 1e-3 * cnt[None, :]
    return {"pop/global": evaluate(g + 1e-6 * np.random.RandomState(0).rand(nu, ni), d, train_idx, test_idx),
            "pop/home-city": evaluate(cc, d, train_idx, test_idx)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    seeds, tune_seeds = ([0, 1], [100]) if a.quick else ([0, 1, 2, 3, 4], [100, 101])
    taus = [0.2] if a.quick else TAUS
    epochs = 2 if a.quick else EPOCHS
    # ---- 1) temperature selection on a validation slice (train: first 65%, val: 65-80%) ----
    best_tau, tune_log = {}, {}
    for name, corr, bat in ARMS:
        sc = {}
        for tau in taus:
            rs = []
            for s in tune_seeds:
                d = make_data(s); n = len(d["ev_u"]); tr = np.arange(int(.65 * n)); va = np.arange(int(.65 * n), int(.8 * n))
                rs.append(train_eval(d, tr, va, corr, bat, tau, s, epochs)["recall"])
            sc[tau] = float(np.mean(rs))
        best_tau[name] = max(sc, key=sc.get); tune_log[name] = sc
        print("tune", name, sc, "->", best_tau[name], flush=True)
    # ---- 2) final runs on the temporal test split ----
    res = {name: [] for name, _, _ in ARMS}; base = {}
    for s in seeds:
        d = make_data(s); n = len(d["ev_u"]); tr = np.arange(int(.8 * n)); te = np.arange(int(.8 * n), n)
        base[s] = baselines(d, tr, te)
        for name, corr, bat in ARMS:
            res[name].append(train_eval(d, tr, te, corr, bat, best_tau[name], s, epochs))
        print("seed", s, "done", round(time.time() - t0), "s", flush=True)
    out = {"best_tau": best_tau, "tune": {k: {str(t): v for t, v in x.items()} for k, x in tune_log.items()},
           "seeds": seeds, "arms": res, "baselines": base, "elapsed_s": time.time() - t0, "quick": a.quick}
    path = "results/results_quick.json" if a.quick else "results/results.json"
    json.dump(out, open(path, "w"), indent=1)
    print("elapsed", round(time.time() - t0), "s ->", path)


if __name__ == "__main__":
    main()
