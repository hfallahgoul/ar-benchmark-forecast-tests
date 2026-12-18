"""Section 6 and Table 4: the application, with the procedure of the calibrated designs (pilot_runner variant allexp:
recursive pilot, nu by Student-t ML, recursive-pilot variance V-hat, keys dE_recB2/dT_recB2), on the SPY data.
Configurations fixed in Section 6: own lags P in {9,25,49,99} at z~=1, P=25 also at z~ in {0.1,10};
estimators (P=25) and implied variance (P=5) at z~ in {0.1,1,10}. Target c5 (5-min subsampled RV from trades).
Usage (from the repository root): python code/run_application.py [WID]  -> output/app/app_<enl>_P<P>_z<zt>.json/.npz
Several workers can run at once with different WID; each configuration is claimed by one worker.
"""
import os, sys, json, time
os.environ.setdefault('P2_FIXEDB_JSON', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixedb_cv_ext.json'))
from importlib.machinery import SourceFileLoader
C = os.path.dirname(os.path.abspath(__file__)) + '/'
app = SourceFileLoader('p2_application', C + 'p2_application.py').load_module()
KW = dict(mg='expand', har_expand=True, nu_method='ml', vrec=True)
JOBS = [('est', 25, 1.0), ('vix', 5, 1.0), ('lags', 25, 1.0), ('lags', 99, 1.0),
        ('est', 25, 0.1), ('est', 25, 10.0), ('vix', 5, 0.1), ('vix', 5, 10.0),
        ('lags', 25, 0.1), ('lags', 25, 10.0), ('lags', 9, 1.0), ('lags', 49, 1.0)]
OUT = os.path.join('output', 'app'); os.makedirs(OUT, exist_ok=True)
wid = sys.argv[1] if len(sys.argv) > 1 else '0'
for enl, P, zt in JOBS:
    tag = f'{OUT}/app_{enl}_P{P}_z{zt:g}'
    if os.path.exists(tag + '.json'): continue
    try: os.close(os.open(tag + '.claim', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    t0 = time.time()
    dates, y, Xr = app.load_data(enl, 'c5')
    out, S = app.run_arrays(enl, y, Xr, zt, 500, P, dates=dates, verbose=False, **KW)
    out.update(target='c5', procedure='allexp')
    import numpy as np
    np.savez_compressed(tag + '.npz', **S)
    json.dump(out, open(tag + '.json.tmp', 'w'), indent=1); os.replace(tag + '.json.tmp', tag + '.json')
    t = out['t']
    print(f'{wid}: {enl} P={P} z={zt:g} {time.time()-t0:.0f}s n={out["n"]} t(dE)={t.get("dE_recB2", float("nan")):.2f} '
          f't(dT)={t.get("dT_recB2", float("nan")):.2f} t(dNC_nw)={t["dNC_nw"]:.2f} t(CW_nw)={t["CW_nw"]:.2f} nu={out["mean"].get("nu",0):.1f}', flush=True)
