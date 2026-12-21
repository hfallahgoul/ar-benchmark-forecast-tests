"""Section 5 queue with a time budget: replications are claimed one at a time, and a worker takes no new
replication once BUDGET_H hours have passed, so that it finishes before the host's 24-hour limit on a task.
Order: null replications 150-274 of the six designs of run_more_nulls.py, then replications 75-274 of the two
misspecified-volatility designs of run_mis_vol.py. Seeds and output as in pilot_runner.py. Run from repo_run:
    python code/run_queue.py WID [BUDGET_H]"""
import os, subprocess, sys, time
C = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('P2_CALIB_OUT', os.path.join(C, '..', 'output', 'calib_v2'))
QUEUE = [(j, 150, 275) for j in ['est_t', 'est_m_t', 'vix_t', 'vix_m_t', 'lags25_t', 'lags99_t']] + \
        [(j, 75, 275) for j in ['est_c_t', 'vix_c_t']]
if __name__ == '__main__':
    wid = sys.argv[1] if len(sys.argv) > 1 else '0'
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    t0 = time.time()
    for job, r0, r1 in QUEUE:
        d = os.path.join(OUT, f'{job}_pilot_allexp')
        for r in range(r0, r1):
            if (time.time() - t0) / 3600 > budget:
                print(f'budget of {budget} h reached; stopping before {job} {r}', flush=True); sys.exit(0)
            if os.path.exists(f'{d}/rep_{r:03d}.json') or os.path.exists(f'{d}/rep_{r:03d}.claim'):
                continue
            subprocess.run([sys.executable, os.path.join(C, 'pilot_runner.py'), job, str(r), str(r + 1), wid, 'allexp'], check=False)
    print('queue empty', flush=True)
