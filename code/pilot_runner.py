"""Pilot screen for the calibrated GARCH-t designs (Paper 2, Section 4.5): the feasible procedure with an
alternative volatility step, on the same paths as p2_calib.one_rep (seed = default_rng([crc32('p2|calib|<label>'), r])).
Variants (all with nu by Student-t ML):  jk  half-pilot jackknife, GARCH pilot m_g = m = 500
                                         mg1500  GARCH pilot of 1500 days, no jackknife
                                         mg1500jk  both
                                         gap500, gap500jk  GARCH pilot (m_g = 500) ending 500 days before the window
                                         expand  GARCH pilot on every pre-window date (fixed-b M = m + T as for the oracle)
                                         allexp  every nuisance parameter on every pre-window date (recursive pilot), with the thm:recursive variance (vrec)
                                         allexpk  the same with the untruncated kappa = k/(3k+6) (thm:unifrec); reps >= 12 of allexp
Usage:  python pilot_runner.py JOB R0 R1 WID VARIANT  -> calib_v2/<JOB>_pilot_<VARIANT>/rep_<r>.json, .npz
"""
import os, sys, json, time, zlib
import numpy as np
from importlib.machinery import SourceFileLoader
os.environ.setdefault('P2_CALIB_OUT', os.path.join('output', 'calib_v2'))
os.environ.setdefault('P2_FIXEDB_JSON', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixedb_cv_ext.json'))
os.environ.setdefault('P2_OUT', os.path.join(os.environ.get('TMPDIR', '/tmp'), 'p2s'))
C = os.path.dirname(os.path.abspath(__file__)) + '/'
cb = SourceFileLoader('p2_calib', C + 'p2_calib.py').load_module(); app = cb.app
VARIANTS = {'jk': dict(jackknife=True, nu_method='ml'), 'mg1500': dict(mg=1500, nu_method='ml'),
            'mg1500jk': dict(mg=1500, jackknife=True, nu_method='ml'),
            'gap500': dict(gap=500, nu_method='ml'), 'gap500jk': dict(gap=500, jackknife=True, nu_method='ml'),
            'expand': dict(mg='expand', nu_method='ml'),
            'allexp': dict(mg='expand', har_expand=True, nu_method='ml', vrec=True),
            'allexpk': dict(mg='expand', har_expand=True, nu_method='kappa', vrec=True)}   # vrec from 14 Dec 17:20 AEDT; allexpk 14 Dec 18:00 AEDT


def one_rep_pilot(job, r, cal, pools, kw):
    import re
    m = re.match(r'^(.+_t)_([sf])(\d+)$', job)     # power jobs: <design>_<s|f><100*lambda>; f = filtered noise
    base, kind, lam = (m.group(1), m.group(2), int(m.group(3)) / 100) if m else (job, 's', 0.0)
    enl, P, innov, _ = cb.JOBS[base][:4]
    zt = cb.JOBS[base][4] if len(cb.JOBS[base]) > 4 else cb.ZT
    label = cb.LABELS.get(job, job)
    g = np.random.default_rng([zlib.crc32(f'p2|calib|{label}'.encode()), r])
    y, Xr = cb.simulate(g, cal, pools, enl, innov, lam=lam, kind=kind, mis=base in cb.MIS)
    out, S = app.run_arrays(enl, y, Xr, zt, cb.M, P, verbose=False, **kw)
    out.update(job=job, rep=r, innov=innov)
    return out, S


if __name__ == '__main__':
    job, r0, r1, wid, var = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    cal, pools = cb.load_cal()
    for r in range(r0, r1):
        var_r = var
        d = f'{cb.OUT}/{job}_pilot_{var_r}'; os.makedirs(d, exist_ok=True)
        res, claim = f'{d}/rep_{r:03d}.json', f'{d}/rep_{r:03d}.claim'
        if os.path.exists(res):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time(); out, S = one_rep_pilot(job, r, cal, pools, VARIANTS[var_r]); out['variant'] = var_r
        np.savez_compressed(f'{d}/rep_{r:03d}.npz', **S)
        json.dump(out, open(res + '.tmp', 'w')); os.replace(res + '.tmp', res)
        print(f'pilot {wid} {var_r}: {job} rep {r} {time.time() - t0:.0f}s t(dT)={out["t"]["dT_fbm"]:.2f} '
              f't(dTJ)={out["t"]["dTJ_fbm"]:.2f}', flush=True)
