"""Section 6.2: the difference between the Clark-West statistic and d^E for the estimator enlargement.
gap = mean over origins of (cw - d^E) per origin = the Jacobian (Stein) correction terms that d^E removes.
Data: output/app/app_est_P25_z<zt>.npz; calibrated null: output/calib_v2/est_t_pilot_allexp reps 75-149.
Output: results/application_cw_gap.json. Batch-means LRV with blocks of 1000 origins for the data z-score."""
import json, numpy as np, glob, os, sys
B = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
os.makedirs(f'{B}/results', exist_ok=True)
def lrv(x, l=1000):
    nb = len(x) // l; b = x[:nb * l].reshape(nb, l).mean(1); return l * b.var(ddof=1)
out = {}
for zt in ['0.1', '1', '10']:
    z = np.load(f'{B}/output/app/app_est_P25_z{zt}.npz'); cw = z['cw'].astype(float); dE = z['dE'].astype(float); g = cw - dE
    out[f'app_z{zt}'] = dict(mean_cw=cw.mean(), mean_dE=dE.mean(), gap=g.mean(), gap_z=g.mean() / np.sqrt(lrv(g) / len(g)))
gaps = []
for f in sorted(glob.glob(f'{B}/output/calib_v2/est_t_pilot_allexp/rep_*.npz')):
    if int(f[-7:-4]) < 75: continue
    z = np.load(f); gaps.append((z['cw'].astype(float) - z['dE'].astype(float)).mean())
gaps = np.array(gaps)
out['null_est_t'] = dict(n=len(gaps), gap_mean=gaps.mean(), gap_sd=gaps.std(ddof=1), gap_q95=np.quantile(gaps, .95), gap_max=gaps.max())
json.dump({k: {a: float(b) for a, b in v.items()} for k, v in out.items()}, open(f'{B}/results/application_cw_gap.json', 'w'), indent=1)
print(json.dumps(out, default=float, indent=1))
