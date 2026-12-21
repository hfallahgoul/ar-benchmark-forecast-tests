"""Tables 1, 2 and 3 of Section 5, and the two-sided rejection rates quoted in Section 5.2.

Inputs: output/calib_v2/<job>_pilot_allexp/rep_*.json/.npz, written by code/run_simulations.py, and
output/calib_v2/calibration.json (code/p2_calib.py calibrate).  The test is the one-sided normal test of
Algorithm 1 with V-hat at b_n = 2T (key dE_recB2 for d^E, dT_recB2 for d^tau); d^NC uses a Newey-West
standard error (key dNC_nw).
Table 1: mean and standard deviation of the t-statistics, one-sided rejection rates at 1, 5 and 10 percent,
         95 percent quantile of the t-statistic (null replications 75 to 274 of each design); the same rates for the
         Clark-West statistic with a Newey-West standard error (key CW_nw), quoted in Section 6.2.
Table 2: per replication, N = d^E - d^tau per origin, batch-means long-run variances with blocks of 4T,
         m_n-hat = LRV(N)/Var(N), ||a||^2 m_n-hat with ||a||^2 = sqrt(Var(N)/2)/sigma^2 and sigma^2 the unconditional
         innovation variance omega/(1-alpha-beta) of the calibration, autocorrelations of N; medians and quartiles.
Table 3: power cells; rejection rates at 1.645 and, for d^tau, at its Table 1 quantile; mean t-statistics;
         the median over replications of LRV(d^tau)/LRV(d^E) (as in Table 2); the efficacy ratio of Corollary 2,
         (1 - m^N/m^E) (V(d^E)/V(d^tau))^{1/2}, with m^E, m^N the means of d^E and N over origins and replications.
Usage (from the repository root): python code/tables_simulations.py   -> results/tables_simulations.json"""
import json, os
import numpy as np
from scipy.stats import norm

O = os.path.join('output', 'calib_v2')
NULL = ['est_t', 'vix_t', 'lags25_t', 'lags99_t']
POWER = [('est_t_f25', 'est_t', 0.25), ('est_t_f40', 'est_t', 0.40), ('vix_t_s07', 'vix_t', 0.07), ('vix_t_s12', 'vix_t', 0.12)]
LEV = (0.01, 0.05, 0.10)


def bm_lrv(x, l):
    nb = len(x) // l; b = np.asarray(x, float)[:nb * l].reshape(nb, l).mean(1)
    return l * b.var(ddof=1)


def acf(x, k):
    x = np.asarray(x, float) - np.mean(x)
    return float(np.dot(x[:-k], x[k:]) / np.dot(x, x))


def reps(job, r0=0, r1=10 ** 6):
    d = os.path.join(O, f'{job}_pilot_allexp')
    for r in range(r0, r1):
        f = os.path.join(d, f'rep_{r:03d}.json')
        if os.path.exists(f):
            yield json.load(open(f)), np.load(f.replace('.json', '.npz'))
        elif r1 < 10 ** 6:
            continue
        else:
            break


g = json.load(open(os.path.join(O, 'calibration.json')))['garch']
sigma2 = g['omega'] / (1 - g['alpha'] - g['beta'])
res = dict(sigma2=sigma2, table1={}, table2={}, table3={})
for d in NULL:
    t = {'dE': [], 'dT': [], 'dNC': [], 'CW': []}; E = []
    for j, z in reps(d, 75, 275):
        t['dE'].append(j['t']['dE_recB2']); t['dT'].append(j['t']['dT_recB2']); t['dNC'].append(j['t']['dNC_nw']); t['CW'].append(j['t']['CW_nw'])
        T = int(j['T']); l = 4 * T
        dE = z['dE'].astype(float); dT = z['dT'].astype(float); N = dE - dT
        vN = N.var(ddof=1); lN = bm_lrv(N, l); a2 = np.sqrt(vN / 2) / sigma2
        E.append(dict(ratio=bm_lrv(dT, l) / bm_lrv(dE, l), m=lN / vN, a2m=a2 * lN / vN, acf1=acf(N, 1), acfT2=acf(N, T // 2)))
    row = {}
    for k, v in t.items():
        v = np.array(v, float)
        row[k] = dict(R=len(v), mean_t=float(v.mean()), sd_t=float(v.std(ddof=1)),
                      rej={str(a): float(np.mean(v > norm.ppf(1 - a))) for a in LEV},
                      q95=float(np.quantile(v, 0.95)) if k in ('dE', 'dT') else None,
                      two_sided_5=float(np.mean(np.abs(v) > norm.ppf(0.975))))
    res['table1'][d] = row
    res['table2'][d] = {k: dict(median=float(np.median([e[k] for e in E])), q25=float(np.percentile([e[k] for e in E], 25)),
                                q75=float(np.percentile([e[k] for e in E], 75))) for k in E[0]}
for cell, base, lam in POWER:
    tE, tT, mE, mN, rat = [], [], [], [], []
    for j, z in reps(cell):
        tE.append(j['t']['dE_recB2']); tT.append(j['t']['dT_recB2'])
        dE = z['dE'].astype(float); dT = z['dT'].astype(float); l = 4 * int(j['T'])
        mE.append(dE.mean()); mN.append((dE - dT).mean()); rat.append(bm_lrv(dT, l) / bm_lrv(dE, l))
    tE, tT = np.array(tE), np.array(tT); qT = res['table1'][base]['dT']['q95']
    r = float(np.mean(mN) / np.mean(mE)); v = float(np.median(rat))
    res['table3'][cell] = dict(lam=lam, R=len(tE), pow_dE=float(np.mean(tE > 1.645)), pow_dT=float(np.mean(tT > 1.645)),
                               pow_dT_sizeadj=float(np.mean(tT > qT)), mean_t_dE=float(tE.mean()), mean_t_dT=float(tT.mean()),
                               lrv_ratio=v, mN_over_mE=r, efficacy_pred=float((1 - r) / np.sqrt(v)),
                               efficacy_obs=float(tT.mean() / tE.mean()))
os.makedirs('results', exist_ok=True)
json.dump(res, open(os.path.join('results', 'tables_simulations.json'), 'w'), indent=1)
for d in NULL:
    r1 = res['table1'][d]; r2 = res['table2'][d]
    print(d, {k: (round(v['mean_t'], 2), round(v['sd_t'], 2), [round(100 * v['rej'][a], 1) for a in v['rej']],
                  None if v['q95'] is None else round(v['q95'], 2), round(100 * v['two_sided_5'], 1)) for k, v in r1.items()})
    print('   ', {k: round(v['median'], 2) for k, v in r2.items()})
for c, v in res['table3'].items():
    print(c, {k: round(x, 2) for k, x in v.items()})
