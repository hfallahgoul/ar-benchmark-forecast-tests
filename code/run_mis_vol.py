"""Section 5: null replications 75-274 for the two misspecified-volatility designs (est_c_t, vix_c_t).
The innovations follow the two-component GARCH of Engle and Lee with the skewed standardised residuals of that fit
(calibrate_comp); the procedure still fits a GARCH(1,1) with symmetric Student-t shocks. Seeds as in
run_simulations.py: replication r of a job is seeded by default_rng([crc32('p2|calib|<label>'), r]).
Run from the repo_run folder, one worker per core:
    python code/run_mis_vol.py WID [--wait]
With --wait the worker first waits until the replications 150-274 of run_more_nulls.py are complete (or have made no
progress for two hours), so that the two batches do not compete for cores.
Results: output/calib_v2/<job>_pilot_allexp/rep_<r>.json and .npz."""
import glob, os, re, subprocess, sys, time
C = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('P2_CALIB_OUT', os.path.join(C, '..', 'output', 'calib_v2'))
PRIOR = ['est_t', 'est_m_t', 'vix_t', 'vix_m_t', 'lags25_t', 'lags99_t']
JOBS = ['est_c_t', 'vix_c_t']


def prior_done():
    n = 0
    for j in PRIOR:
        for f in glob.glob(os.path.join(OUT, f'{j}_pilot_allexp', 'rep_*.json')):
            m = re.search(r'rep_(\d+)\.json$', f)
            if m and 150 <= int(m.group(1)) <= 274:
                n += 1
    return n


if __name__ == '__main__':
    wid = sys.argv[1] if len(sys.argv) > 1 else '0'
    if '--wait' in sys.argv:
        last, t_last = -1, time.time()
        while True:
            n = prior_done()
            if n >= 125 * len(PRIOR):
                break
            if n != last:
                last, t_last = n, time.time()
            elif time.time() - t_last > 7200:
                print(f'no progress for two hours at {n} replications; starting', flush=True)
                break
            time.sleep(300)
    for job in JOBS:
        subprocess.run([sys.executable, os.path.join(C, 'pilot_runner.py'), job, '75', '275', wid, 'allexp'], check=False)
