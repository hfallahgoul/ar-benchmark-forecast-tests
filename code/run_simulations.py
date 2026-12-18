"""Section 5: every replication behind Tables 1-3 and Figure 1.

Null designs (Tables 1 and 2, Figure 1): est_t, vix_t, lags25_t, lags99_t, replications 75 to 149.
Power cells (Table 3): est_t_f25 and est_t_f40 (signal lambda = 0.25, 0.40), replications 0 to 29;
                       vix_t_s07 and vix_t_s12 (lambda = 0.07, 0.12), replications 0 to 39.
Misspecified responses (Table 4, Section 5.3): est_m_t and vix_m_t, replications 75 to 149; these need
                       python code/p2_calib.py calibrate_mis   (once, after calibrate).
Replication r of a job is seeded by default_rng([crc32('p2|calib|<label>'), r]), so any single replication can be
rerun on its own and the paper's replications are reproduced exactly.  Each replication runs the procedure of
Algorithm 1 (pilot_runner.py, variant 'allexp') on a simulated path of 7,711 days and writes
output/calib_v2/<job>_pilot_allexp/rep_<r>.json (summary) and .npz (per-origin series).
A replication takes about ten minutes on one core.  Several workers can run at once, from the repository root:
    python code/p2_calib.py calibrate          # once: fits the designs to the data, output/calib_v2/calibration.*
    python code/p2_calib.py calibrate_mis      # once: the misspecified-response equations, calibration_mis.*
    python code/run_simulations.py WID         # one worker; start as many as there are cores, each with its own WID
Each worker claims replications that no other worker has claimed and stops when none is left."""
import os, subprocess, sys
C = os.path.dirname(os.path.abspath(__file__))
JOBS = [('est_t', 75, 150), ('vix_t', 75, 150), ('lags25_t', 75, 150), ('lags99_t', 75, 150),
        ('est_t_f25', 0, 30), ('est_t_f40', 0, 30), ('vix_t_s07', 0, 40), ('vix_t_s12', 0, 40),
        ('est_m_t', 75, 150), ('vix_m_t', 75, 150)]
if __name__ == '__main__':
    wid = sys.argv[1] if len(sys.argv) > 1 else '0'
    for job, r0, r1 in JOBS:
        subprocess.run([sys.executable, os.path.join(C, 'pilot_runner.py'), job, str(r0), str(r1), wid, 'allexp'], check=False)
