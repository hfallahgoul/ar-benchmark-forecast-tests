"""Section 2: the autoregressive example. Mean of the fixed-weight differential d^NC relative to its credit
sigma^2 E||a||^2, at the sharp null, Gaussian innovations (sigma=1), T=250, ridge penalty z=1.
Benchmark: intercept only ('int', weights fixed given F0: control) or intercept + y_{t-1} ('ar1', rho=0.9).
Features: P exogenous Gaussian AR(1) with persistence phi, unit variance, entering with lag one.
The epsilon_{T+1} term has conditional mean zero and is omitted (it does not change the mean).
Usage: python code/section2_example.py 20000 20261215   -> one JSON line per design (the paper's run)."""
import numpy as np, json, sys
def one(rng, T, P, phi, rho, z, bench):
    e = rng.standard_normal(T + 1); y = np.empty(T + 1); y[0] = rng.standard_normal() / np.sqrt(1 - rho**2)
    for t in range(1, T + 1): y[t] = rho * y[t-1] + e[t]
    E = e[1:]
    H = np.column_stack([np.ones(T), y[:-1]]) if bench == 'ar1' else np.ones((T, 1))
    h = np.array([1.0, y[T]]) if bench == 'ar1' else np.array([1.0])
    x = np.empty((T + 1, P)); x[0] = rng.standard_normal(P); sd = np.sqrt(1 - phi**2)
    for t in range(1, T + 1): x[t] = phi * x[t-1] + sd * rng.standard_normal(P)
    X, s = x[:-1], x[T]
    K = H @ np.linalg.inv(H.T @ H); M = np.eye(T) - K @ H.T; MX = M @ X
    a = MX @ np.linalg.solve(X.T @ MX / T + z * np.eye(P), s) / T; q = K @ h
    aE, qE, A2 = a @ E, q @ E, a @ a
    return -2 * qE * aE, A2 - aE**2, A2
if __name__ == '__main__':
    reps, seed = int(sys.argv[1]), int(sys.argv[2]); T, rho, z = 250, 0.9, 1.0
    for k, (bench, P, phi) in enumerate([(b, P, f) for b in ('int', 'ar1') for P in (25, 100) for f in (0.0, 0.9, 0.99)]):
        rng = np.random.default_rng([seed, k]); o = np.array([one(rng, T, P, phi, rho, z, bench) for _ in range(reps)])
        d = o[:, 0] + o[:, 1]; m = o[:, 2].mean()
        print(json.dumps(dict(bench=bench, T=T, P=P, phi=phi, rho=rho, z=z, reps=reps, ratio=d.mean() / m,
              se=d.std(ddof=1) / np.sqrt(reps) / m, var_part=o[:, 1].mean() / m, cross_part=o[:, 0].mean() / m)), flush=True)
