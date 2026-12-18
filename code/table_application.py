"""Table 5: the application.  Inputs: output/app/app_<enl>_P<P>_z<ztilde>.json/.npz (code/run_application.py).
Columns: percentage change of the out-of-sample mean squared error of the enlarged model relative to the HAR,
100 times the mean of d^E over origins, and the t-statistics of d^E and d^tau (one-sided normal test of
Algorithm 1, V-hat at b_n = 2T), of d^NC and of the Clark-West statistic (Newey-West standard errors).
Usage (from the repository root): python code/table_application.py   -> results/table_application.json"""
import json, os
import numpy as np
ROWS = [('lags', 9, 1), ('lags', 25, 0.1), ('lags', 25, 1), ('lags', 25, 10), ('lags', 49, 1), ('lags', 99, 1),
        ('est', 25, 0.1), ('est', 25, 1), ('est', 25, 10), ('vix', 5, 0.1), ('vix', 5, 1), ('vix', 5, 10)]
out = []
for enl, P, zt in ROWS:
    f = os.path.join('output', 'app', f'app_{enl}_P{P}_z{zt:g}')
    j = json.load(open(f + '.json')); z = np.load(f + '.npz'); t = j['t']
    out.append(dict(enlargement=enl, P=P, ztilde=zt, n=j['n'], first_forecast=j['first_forecast'], last_forecast=j['last_forecast'],
                    dMSE_pct=100 * (j['mse_enl'] / j['mse_bench'] - 1), mean_dE_x100=100 * float(z['dE'].astype(float).mean()),
                    t_dE=t['dE_recB2'], t_dT=t['dT_recB2'], t_dNC=t['dNC_nw'], t_CW=t['CW_nw']))
    r = out[-1]
    print(f"{enl:5s} P={P:3d} z={zt:<4g} dMSE={r['dMSE_pct']:7.2f}  100dE={r['mean_dE_x100']:6.2f}  "
          f"t: dE={r['t_dE']:6.2f} dT={r['t_dT']:6.2f} dNC={r['t_dNC']:6.2f} CW={r['t_CW']:6.2f}")
os.makedirs('results', exist_ok=True)
json.dump(out, open(os.path.join('results', 'table_application.json'), 'w'), indent=1)
