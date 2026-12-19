"""Entry point.  python run.py --quick   (smoke, ~1 min)   |   python run.py   (full)

Pre-registered protocol is in README.md.  Tuning of (eps, UCB c, LinUCB alpha) uses seeds 10000+ in the
dynamic/delay-0 world; final evaluation uses seeds 0..N-1.  Same tuned values are used in all settings.
"""
import argparse, json, time
import numpy as np
from world import World
from sim import run_one
from replay import replay_estimate

POLICIES = ['random', 'oracle', 'greedy', 'eps', 'ucb1', 'ts', 'ts_prior', 'linucb_dis', 'linucb_hyb']
SETTINGS = {'stationary_d0': (False, 0), 'dynamic_d0': (True, 0), 'dynamic_short': (True, 3), 'dynamic_long': (True, 15)}
GRID = {'eps': ('eps', [0.02, 0.05, 0.1]), 'ucb1': ('c', [0.1, 0.3, 1.0]),
        'linucb_dis': ('alpha', [0.1, 0.3, 1.0]), 'linucb_hyb': ('alpha', [0.1, 0.3, 1.0])}


def tune(n):
    best = {}
    for pol, (key, vals) in GRID.items():
        res = []
        for v in vals:
            reg = [run_one(World(10000 + s), pol, {key: v}, 0, 10000 + s)['regret'] for s in range(n)]
            res.append((float(np.mean(reg)), v))
        best[pol] = {key: min(res)[1], '_grid': res}
        print('tuned', pol, best[pol], flush=True)
    return best


def boot_ci(x, rng, B=2000):
    x = np.asarray(x); m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    N, NT, NREP = (6, 4, 30) if a.quick else (100, 20, 200)
    T0 = time.time(); out = {'n_runs': N, 'quick': a.quick}
    tuned = tune(NT); out['tuned'] = tuned
    params = {p: {k: v for k, v in d.items() if not k.startswith('_')} for p, d in tuned.items()}
    raw = {}
    for sname, (dyn, delay) in SETTINGS.items():
        for pol in POLICIES:
            runs = [run_one(World(s, dynamic=dyn), pol, params.get(pol), delay, s) for s in range(N)]
            raw[(sname, pol)] = runs
        print('setting done', sname, round(time.time() - T0), 's', flush=True)
    rng = np.random.RandomState(1)
    out['results'] = {}
    for (sname, pol), runs in raw.items():
        d = {}
        for m in ['value', 'regret', 'new_share', 'new_imp_share', 'ttd', 'detected_frac']:
            v = np.array([r[m] for r in runs]); v = v[~np.isnan(v)]
            d[m] = {'mean': float(v.mean()) if len(v) else None, 'std': float(v.std(ddof=1)) if len(v) > 1 else None}
        out['results'].setdefault(sname, {})[pol] = d
    # paired comparisons (same seeds => same world)
    def paired(sname, p1, p2, m='regret'):
        diff = np.array([x[m] - y[m] for x, y in zip(raw[(sname, p1)], raw[(sname, p2)])])
        return {'mean_diff': float(diff.mean()), 'ci95': boot_ci(diff, rng)}
    comp = {}
    for p in ['ts', 'ucb1', 'ts_prior', 'linucb_hyb', 'linucb_dis', 'eps']:
        comp['dyn_d0_%s_minus_greedy' % p] = paired('dynamic_d0', p, 'greedy')
    comp['dyn_d0_ts_prior_minus_ts'] = paired('dynamic_d0', 'ts_prior', 'ts')
    comp['dyn_d0_hyb_minus_dis'] = paired('dynamic_d0', 'linucb_hyb', 'linucb_dis')
    comp['dyn_d0_ts_prior_minus_ts_ttd'] = paired('dynamic_d0', 'ts_prior', 'ts', 'ttd')
    comp['stat_d0_ts_minus_greedy'] = paired('stationary_d0', 'ts', 'greedy')
    # delay degradation: regret(long)-regret(d0), per seed, TS vs UCB1; difference of degradations
    deg = {}
    for p in ['ts', 'ucb1', 'greedy']:
        deg[p] = np.array([l['regret'] - z['regret'] for l, z in zip(raw[('dynamic_long', p)], raw[('dynamic_d0', p)])])
    out['delay_degradation'] = {p: {'mean': float(v.mean()), 'ci95': boot_ci(v, rng)} for p, v in deg.items()}
    dd = deg['ts'] - deg['ucb1']
    out['delay_degradation']['ts_minus_ucb1'] = {'mean': float(dd.mean()), 'ci95': boot_ci(dd, rng)}
    out['paired'] = comp
    out['curves'] = {pol: np.mean([r['_cum_regret'] for r in raw[('dynamic_d0', pol)]], 0).tolist() for pol in POLICIES}
    # offline replay variance vs K at fixed log size T_LOG
    T_LOG = 2000; rep = {}
    for K in [2, 5, 10, 20, 50, 100]:
        errs, ms = [], []
        for i in range(NREP):
            est, tv, m = replay_estimate(K, T_LOG, np.random.RandomState(50000 + 1000 * K + i))
            if not np.isnan(est): errs.append(est - tv); ms.append(m)
        errs = np.array(errs)
        rep[str(K)] = {'bias': float(errs.mean()), 'se_of_bias': float(errs.std(ddof=1) / np.sqrt(len(errs))),
                       'std': float(errs.std(ddof=1)), 'mean_matched': float(np.mean(ms)), 'n_valid': len(errs)}
    out['replay'] = rep
    out['elapsed_s'] = time.time() - T0
    fn = 'results/results_quick.json' if a.quick else 'results/results.json'
    json.dump(out, open(fn, 'w'), indent=1)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for pol in POLICIES: ax[0].plot(out['curves'][pol], label=pol)
        ax[0].set_title('Dynamic world, delay 0: mean cumulative regret'); ax[0].set_xlabel('round'); ax[0].legend(fontsize=7)
        ks = [2, 5, 10, 20, 50, 100]; ax[1].loglog(ks, [rep[str(k)]['std'] for k in ks], 'o-')
        ax[1].set_title('Replay estimator error std vs K (T=%d logs)' % T_LOG); ax[1].set_xlabel('K')
        plt.tight_layout(); plt.savefig('results/summary_quick.png' if a.quick else 'results/summary.png', dpi=110)
    except Exception as e:
        print('plot failed', e)
    print(json.dumps({k: out[k] for k in ['delay_degradation', 'paired', 'replay']}, indent=1)); print('elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
