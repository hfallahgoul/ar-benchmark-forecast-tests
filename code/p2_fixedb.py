"""Fixed-b critical values for the Bartlett-studentised t-statistic (Kiefer and Vogelsang, 2005).

The limit of t = sqrt(n) xbar / sqrt(LRV_Bartlett(M)) with M/n -> b is free of nuisance parameters.
It is simulated here by its finite-sample analogue with iid N(0,1) data of length n_grid, which is
the same functional of the partial-sum process.  Output: fixedb_cv.json beside this file, with
two-sided 5% (quantile 0.95 of |t|) and one-sided 5% (quantile 0.95 of t) critical values on a grid
of b = M/n.  Usage: python p2_fixedb.py [draws] [n_grid] [output path]
"""
import os, sys, json
import numpy as np

B_GRID = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def simulate(draws=40000, n=2000, seed=20261212):
    g = np.random.default_rng(seed); Ms = [max(0, int(round(b * n))) for b in B_GRID]; Mmax = max(Ms)
    T2, T1 = {b: [] for b in B_GRID}, {b: [] for b in B_GRID}
    m = 1 << int(np.ceil(np.log2(2 * n)))
    for start in range(0, draws, 2000):
        x = g.standard_normal((min(2000, draws - start), n))
        u = x - x.mean(1, keepdims=True)
        f = np.fft.rfft(u, m, axis=1); ac = np.fft.irfft(f * np.conj(f), m, axis=1)[:, :Mmax + 1] / n
        mean = x.mean(1)
        for b, M in zip(B_GRID, Ms):
            h = np.arange(1, M + 1); w = 1 - h / (M + 1.0)
            v = ac[:, 0] + 2 * (ac[:, 1:M + 1] @ w if M else 0)
            t = np.sqrt(n) * mean / np.sqrt(v)
            T2[b].append(np.abs(t)); T1[b].append(t)
    out = dict(b_over_n=B_GRID, two=[float(np.quantile(np.concatenate(T2[b]), 0.95)) for b in B_GRID],
               one=[float(np.quantile(np.concatenate(T1[b]), 0.95)) for b in B_GRID], draws=draws, n_grid=n)
    return out


if __name__ == '__main__':
    out = simulate(int(sys.argv[1]) if len(sys.argv) > 1 else 40000, int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
    path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixedb_cv.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out, indent=1))
