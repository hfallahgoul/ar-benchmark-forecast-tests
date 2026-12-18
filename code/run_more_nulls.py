"""Section 5: null replications 150-274 for the four null designs and the two misspecified-response designs,
bringing each to 200 (replications 75-274). Same seeds rule as run_simulations.py: replication r of a job is
seeded by default_rng([crc32('p2|calib|<label>'), r]). Run from the repo_run folder, one worker per core:
    python code/run_more_nulls.py WID
Each worker claims replications no other worker has claimed (pilot_runner claim files) and stops when none is left.
Results: output/calib_v2/<job>_pilot_allexp/rep_<r>.json and .npz."""
import os, subprocess, sys
C = os.path.dirname(os.path.abspath(__file__))
JOBS = ['est_t', 'est_m_t', 'vix_t', 'vix_m_t', 'lags25_t', 'lags99_t']
if __name__ == '__main__':
    wid = sys.argv[1] if len(sys.argv) > 1 else '0'
    for job in JOBS:
        subprocess.run([sys.executable, os.path.join(C, 'pilot_runner.py'), job, '150', '275', wid, 'allexp'], check=False)
