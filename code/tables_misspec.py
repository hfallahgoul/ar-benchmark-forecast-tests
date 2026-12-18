"""Table S: size under misspecified responses (designs est_m_t and vix_m_t, replications 75-149).

Reads output/calib_v2/{est,vix}_m_t_pilot_allexp/rep_*.json and .npz; writes tables/tab_misspec.tex and
results/misspec_summary.json. Statistics: d^E and d^tau with the one-sided normal test of Algorithm 1
(variance at b_n = 2T), Clark-West with a Newey-West standard error, and the mean over origins of the
Clark-West differential minus d^E (the correction terms)."""
import os, glob, json
import numpy as np

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f'{B}/output/calib_v2'
ROWS = [('dE_recB2', r'$d^E$'), ('dT_recB2', r'$d^\tau$'), ('CW_nw', r'Clark--West, Newey--West')]
DESIGNS = [('est_m_t', 'Estimators'), ('vix_m_t', 'Implied variance')]


def summary(job):
    fs = sorted(glob.glob(f'{C}/{job}_pilot_allexp/rep_*.json'))
    J = [json.load(open(f)) for f in fs]
    out = dict(n=len(J))
    for k, _ in ROWS:
        t = np.array([j['t'][k] for j in J])
        out[k] = dict(mean=t.mean(), sd=t.std(ddof=1), r1=np.mean(t > 2.326) * 100, r5=np.mean(t > 1.645) * 100,
                      r10=np.mean(t > 1.282) * 100, q95=float(np.quantile(t, .95)), two5=np.mean(abs(t) > 1.96) * 100)
    g = np.array([(np.load(f[:-5] + '.npz')['cw'].astype(float) - np.load(f[:-5] + '.npz')['dE'].astype(float)).mean() for f in fs])
    out['cw_gap'] = dict(mean=g.mean(), sd=g.std(ddof=1), q95=float(np.quantile(g, .95)), max=g.max())
    return out


def f(x):
    return f'${x:.2f}$' if x < 0 else f'{x:.2f}'


res = {job: summary(job) for job, _ in DESIGNS}
lines = [r'\begin{tabular}{llcccccc}', r'\toprule',
         r'& & \multicolumn{2}{c}{$t$-statistic} & \multicolumn{3}{c}{Rejection rate (\%)} & \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}',
         r'Design & Statistic & Mean & s.d. & 1\% & 5\% & 10\% & 95\% quantile\\', r'\midrule']
for i, (job, name) in enumerate(DESIGNS):
    if i:
        lines.append(r'\addlinespace')
    for j, (k, lab) in enumerate(ROWS):
        s = res[job][k]
        lines.append(f"{name if j == 0 else ''} & {lab} & {f(s['mean'])} & {s['sd']:.2f} & {s['r1']:.1f} & {s['r5']:.1f} & {s['r10']:.1f} & {f(s['q95'])}\\\\")
lines += [r'\bottomrule', r'\end{tabular}']
os.makedirs(f'{B}/tables', exist_ok=True); os.makedirs(f'{B}/results', exist_ok=True)
open(f'{B}/tables/tab_misspec.tex', 'w').write('\n'.join(lines) + '\n')
json.dump(res, open(f'{B}/results/misspec_summary.json', 'w'), indent=1, default=float)
print('\n'.join(lines)); print(json.dumps({j: res[j]['cw_gap'] for j in res}, indent=1, default=float))
