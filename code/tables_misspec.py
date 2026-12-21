"""Table 4: size under misspecification, replications 75-274 of each design.
Panel A, misspecified responses (est_m_t, vix_m_t): the feature equations fitted to the data with second lags and
squared and negative-part innovation terms (p2_calib.py calibrate_mis).
Panel B, misspecified volatility (est_c_t, vix_c_t): the innovations follow the two-component GARCH of Engle and Lee
fitted to the HAR residuals, driven by that fit's skewed standardised residuals (p2_calib.py calibrate_comp).
In both panels the procedure is unchanged (GARCH(1,1) with Student-t shocks, linear response projection).
Reads output/calib_v2/<job>_pilot_allexp/rep_*.json and .npz; writes tables/tab_misspec.tex and
results/misspec_summary.json. Statistics: d^E and d^tau with the one-sided normal test of Algorithm 1
(variance at b_n = 2T), Clark-West with a Newey-West standard error, and the mean over origins of the
Clark-West differential minus d^E (the correction terms)."""
import os, json
import numpy as np

B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f'{B}/output/calib_v2'
ROWS = [('dE_recB2', r'$d^E$'), ('dT_recB2', r'$d^\tau$'), ('CW_nw', r'Clark--West, Newey--West')]
PANELS = [('A. Misspecified responses', [('est_m_t', 'Estimators'), ('vix_m_t', 'Implied variance')]),
          ('B. Misspecified volatility', [('est_c_t', 'Estimators'), ('vix_c_t', 'Implied variance')])]


def summary(job):
    fs = [f'{C}/{job}_pilot_allexp/rep_{r:03d}.json' for r in range(75, 275)]
    fs = [f for f in fs if os.path.exists(f)]
    J = [json.load(open(f)) for f in fs]
    out = dict(n=len(J))
    for k, _ in ROWS:
        t = np.array([j['t'][k] for j in J])
        out[k] = dict(mean=t.mean(), sd=t.std(ddof=1), r1=np.mean(t > 2.326) * 100, r5=np.mean(t > 1.645) * 100,
                      r10=np.mean(t > 1.282) * 100, q95=float(np.quantile(t, .95)), two5=np.mean(abs(t) > 1.96) * 100)
    g = []
    for f in fs:
        z = np.load(f[:-5] + '.npz'); g.append((z['cw'].astype(float) - z['dE'].astype(float)).mean())
    g = np.array(g)
    out['cw_gap'] = dict(mean=g.mean(), sd=g.std(ddof=1), q95=float(np.quantile(g, .95)), max=g.max())
    return out


def f(x):
    return f'${x:.2f}$' if x < 0 else f'{x:.2f}'


res = {}
lines = [r'\begin{tabular}{llcccccc}', r'\toprule',
         r'& & \multicolumn{2}{c}{$t$-statistic} & \multicolumn{3}{c}{Rejection rate (\%)} & \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}',
         r'Design & Statistic & Mean & s.d. & 1\% & 5\% & 10\% & 95\% quantile\\', r'\midrule']
for p, (title, designs) in enumerate(PANELS):
    if p:
        lines.append(r'\midrule')
    lines.append(r'\multicolumn{8}{l}{\textit{' + title + r'}}\\')
    for i, (job, name) in enumerate(designs):
        res[job] = summary(job)
        if i:
            lines.append(r'\addlinespace')
        for j, (k, lab) in enumerate(ROWS):
            s = res[job][k]
            lines.append(f"{name if j == 0 else ''} & {lab} & {f(s['mean'])} & {s['sd']:.2f} & {s['r1']:.1f} & {s['r5']:.1f} & {s['r10']:.1f} & {f(s['q95'])}\\\\")
lines += [r'\bottomrule', r'\end{tabular}']
os.makedirs(f'{B}/tables', exist_ok=True); os.makedirs(f'{B}/results', exist_ok=True)
open(f'{B}/tables/tab_misspec.tex', 'w').write('\n'.join(lines) + '\n')
json.dump(res, open(f'{B}/results/misspec_summary.json', 'w'), indent=1, default=float)
print('\n'.join(lines))
print(json.dumps({j: dict(n=res[j]['n'], two5={k: round(res[j][k]['two5'], 1) for k, _ in ROWS}, **res[j]['cw_gap']) for j in res}, indent=1, default=float))
