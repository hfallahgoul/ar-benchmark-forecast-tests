"""Table S.2: the counterexample of Proposition S.5 at T = 10, z = 2, oracle sigma^2 = 1.
For lambda in {0.10, 0.15, 0.20}: the closed forms of the accuracy gain and of E d^{S2}_t, their means over the
rolling score in twenty batches of 400,000 origins, the long-run standard deviation omega of d^{S2}_t from
2,000,000 origins (Bartlett weights of one up to lag 3T+1, where the score's autocovariances end), the
standardised mean E d^{S2}_t / omega, and the number of origins at which a one-sided 5 percent test rejects with
probability 0.95, ((z_0.95 + z_0.95) omega / E d^{S2}_t)^2.
Usage (from the repository root): python code/supp_tableS1.py   -> results/supp_tableS1.json"""
import json, math, os, zlib
import numpy as np
T, z = 10, 2.0; alpha = 1 / (1 + z)


def closed(h):
    tau = 1 + 2 * h
    return (h * (888 * h**3 + 860 * h**2 + 189 * h - 11) / (315 * tau**3),
            h * (888 * h**3 + 924 * h**2 + 259 * h + 8) / (315 * tau**3))


def rolling(lam, n, rng):
    """Per-origin d^{S2}_t and its systematic part 2FG - G^2 over n consecutive origins of the design."""
    N = n + 3 * T + 5
    U = rng.standard_normal(N); eps = rng.standard_normal(N)
    s = np.zeros(N); s[T + 1:] = U[T:-1] - U[:N - T - 1]          # s_t = U_{t-1} - U_{t-T-1}
    y = lam * s + eps
    ts = np.arange(2 * T + 2, 2 * T + 2 + n)
    idx = ts[:, None] + np.arange(-T, 0)[None, :]
    Y = y[idx]; Xf = y[idx - T]
    Xbar = Xf.mean(1, keepdims=True); PX = Xf - Xbar; S = (PX**2).sum(1, keepdims=True)
    c = alpha * PX / S; R = y[ts - T] - Xbar[:, 0]; a = c * R[:, None]
    e = y[ts] - Y.mean(1); g = (a * Y).sum(1); ua = c[:, 0]
    d = 2 * e * (g - ua) - (g - ua)**2 + (a * a).sum(1) + ua**2
    mu = lam * s[idx]; F = lam * s[ts] - mu.mean(1); G = (a * mu).sum(1)
    return d, 2 * F * G - G**2


if __name__ == '__main__':
    res = {}
    for lam in (0.1, 0.15, 0.2):
        g = np.random.default_rng([zlib.crc32(f'p2|counter|{lam}'.encode()), 0]); mu_c, ed_c = closed(lam ** 2)
        D, M = [], []
        for _ in range(20):
            d, m2 = rolling(lam, 400_000, g); D.append(d.mean()); M.append(m2.mean())
        d, _ = rolling(lam, 2_000_000, g); x = d - d.mean(); n = len(x)
        omega = math.sqrt(x @ x / n + 2 * sum((x[k:] @ x[:-k]) / n for k in range(1, 3 * T + 2)))
        res[str(lam)] = dict(mu_closed=mu_c, EdS2_closed=ed_c, EdS2_sim=float(np.mean(D)), EdS2_se=float(np.std(D) / math.sqrt(20)),
                             mu_sim=float(np.mean(M)), mu_se=float(np.std(M) / math.sqrt(20)), omega=omega, ratio=ed_c / omega,
                             n95=((2 * 1.645) * omega / ed_c) ** 2)
        print(lam, {k: round(v * (1e4 if k[:2] in ('mu', 'Ed') else 1), 3) for k, v in res[str(lam)].items()}, flush=True)
    os.makedirs('results', exist_ok=True)
    json.dump(res, open(os.path.join('results', 'supp_tableS1.json'), 'w'), indent=1)
