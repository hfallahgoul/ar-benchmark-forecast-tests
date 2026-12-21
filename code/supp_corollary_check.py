"""Table S.3: check of the two variance conditions of Corollary ccor:eff in the AR(1) example of
section 2. Gaussian, sigma=1, AR(1) benchmark (rho=0.9, intercept + lag) vs fixed weights a0, q0 of the intercept-only
benchmark; Jacobians J_a, J_q by forward differences in the window shocks. d^E = 2(e1 - q'E + tr Jq)(a'E - tr Ja) + 2 q'a + 2 tr(Jq Ja).
"""
import numpy as np
from scipy.signal import lfilter

def wts(E, y0, X, s, rho, z, bench):
    T = len(E); y = lfilter([1.0], [1.0, -rho], E, zi=[rho * y0])[0]       # y_1..y_T
    ylag = np.concatenate([[y0], y[:-1]])
    H = np.column_stack([np.ones(T), ylag]) if bench == 'ar1' else np.ones((T, 1))
    h = np.array([1.0, y[-1]]) if bench == 'ar1' else np.array([1.0])
    G = np.linalg.inv(H.T @ H); MX = X - H @ (G @ (H.T @ X))
    a = MX @ np.linalg.solve(X.T @ MX / T + z * np.eye(X.shape[1]), s) / T; q = H @ (G @ h)
    return a, q
def one(rng, T, P, phi, rho, z, fd=1e-6):
    E = rng.standard_normal(T); e1 = rng.standard_normal(); y0 = rng.standard_normal() / np.sqrt(1 - rho**2)
    x = np.empty((T + 1, P)); x[0] = rng.standard_normal(P); sd = np.sqrt(1 - phi**2)
    for t in range(1, T + 1): x[t] = phi * x[t-1] + sd * rng.standard_normal(P)
    X, s = x[:-1], x[T]
    a, q = wts(E, y0, X, s, rho, z, 'ar1'); a0, q0 = wts(E, y0, X, s, rho, z, 'int')
    Ja = np.empty((T, T)); Jq = np.empty((T, T))
    for j in range(T):
        Ep = E.copy(); Ep[j] += fd; ap, qp = wts(Ep, y0, X, s, rho, z, 'ar1')
        Ja[:, j] = (ap - a) / fd; Jq[:, j] = (qp - q) / fd
    Va = a @ E - np.trace(Ja); eq = (e1 - q @ E) + np.trace(Jq)
    dE = 2 * eq * Va + 2 * (q @ a) + 2 * np.sum(Jq * Ja.T)
    N = Va**2 - a @ a - np.sum(Ja * Ja.T)
    dE0 = 2 * (e1 - q0 @ E) * (a0 @ E); N0 = (a0 @ E)**2 - a0 @ a0
    return dE, dE0, N, N0, a0 @ a0, (a - a0) @ (a - a0), a @ a


def cell(T, P, phi, R, rho=0.9, z=1.0, seed=20261216):
    """Statistics of Table S.3 for one cell, from R independent windows."""
    rng = np.random.default_rng([seed, T, int(round(100 * phi))])
    o = np.array([one(rng, T, P, phi, rho, z) for _ in range(R)])
    dE, dE0, N, N0, a02, da2, a2 = o.T
    k = 2                                                        # intercept and one lag
    return dict(T=T, P=P, phi=phi, R=R,
                Eda_over_a_times_T=float(T * da2.mean() / a02.mean()),            # T E||a - a0||^2 / E||a0||^2
                C1=float(T * np.var(dE - dE0) / (k * a02.mean())),        # condition one
                rel2=float(np.var(N - N0) / np.mean(a02 ** 2)),           # condition two
                mean_dE_z=float(dE.mean() / (dE.std() / np.sqrt(R))))      # centring check


if __name__ == '__main__':
    import json, os, sys
    cells = [(125, 12, 300), (250, 25, 300), (500, 50, 200)]
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None
    out = [cell(T, P, phi, R) for T, P, R in cells if only in (None, T) for phi in (0.0, 0.9, 0.99)]
    for r in out:
        print(json.dumps(r), flush=True)
    if only is None:
        os.makedirs('results', exist_ok=True)
        json.dump(out, open(os.path.join('results', 'supp_corollary_check.json'), 'w'), indent=1)
