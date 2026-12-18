"""
Note LT: Stein correction for lagged-target benchmarks -- simulation and check code.

Reproduces the numbers in Section 7 of LT_lagged_target.tex:
  * Jacobian checks against finite differences (AR, HAR own-lag, window-standardised)
  * Table (decomp): decomposition of kappa_a - 1           -> kappa_decomposition.json
  * Table (exact):  oracle means of d_CC, d_S, d_S2         -> exactness.json
  * Table (size):   feasible size of d_CC, d_S, d_S2        -> size_grid.json, size_ownlag_S2.json, size_har_S2.json

Estimator (paper Section 5, ldv_scope/kappa_map.py): benchmark OLS on H (intercept + linear filters of y);
enlargement = ridge of benchmark residuals on the H-residualised features, a = M X Gamma^{-1} s / T.

Seeds: crc32 of the design label. NOTE: the size_grid.json filed with the note was produced by an
earlier run that seeded with Python's salted hash(); rerunning this script reproduces it in
distribution, not draw for draw.

Usage:  python lt_stein_sims.py [check|decomp|exact|size|all]
"""
import json, math, os, sys, time, zlib
import numpy as np

OUT = os.environ.get("LT_OUT", "lt_stein")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- building blocks
def psi_ar(coef, T):
    """Impulse response psi_0..psi_T of y_t = sum_j coef_j y_{t-j} + eps_t."""
    p = len(coef); psi = np.zeros(T + 1); psi[0] = 1.0
    for k in range(1, T + 1):
        psi[k] = sum(coef[j] * psi[k - 1 - j] for j in range(p) if k - 1 - j >= 0)
    return psi


def har_coefs(b=(0.35, 0.35, 0.25)):
    c = np.zeros(22); c[0] += b[0]; c[:5] += b[1] / 5; c[:22] += b[2] / 22
    return c


def conv_filter(f, psi, T):
    """g[k] = sum_l f_l psi_{k-l}: response of a filtered column to an innovation k periods back."""
    g = np.zeros(T + 1)
    for l, c in f.items():
        g[l:] += c * psi[:T + 1 - l]
    return g


def toe(g, T):
    idx = np.arange(T); d = idx[:, None] - idx[None, :]
    return np.where(d >= 0, g[np.clip(d, 0, T)], 0.0)


HAR_FILT = [None, {1: 1.0}, {l: 1 / 5 for l in range(1, 6)}, {l: 1 / 22 for l in range(1, 23)}]
AR3_FILT = [None, {1: 1.0}, {2: 1.0}, {3: 1.0}]


def origin(H, X, s, h, Yw, z, Hfilt, Xfilt, psi, standardize=False, needJ=True):
    """Weights a, q and their Jacobians wrt the window innovations (Lemmas jac and std of the note).
    H: T x k (column 0 = intercept), X: T x P raw features, s, h: forecast-row regressors.
    Hfilt / Xfilt: per column, None (F0-measurable) or dict lag -> coefficient on y."""
    T, P = X.shape
    HtH_inv = np.linalg.inv(H.T @ H); K = H @ HtH_inv; beta = HtH_inv @ (H.T @ Yw)
    mu = X.mean(0) if standardize else np.zeros(P)
    Xc = X - mu
    sd2 = (Xc ** 2).mean(0) if standardize else np.ones(P)
    MX = X - K @ (H.T @ X)
    Gi = np.linalg.inv(MX.T @ MX / T + z * np.diag(sd2))
    w = Gi @ (s - mu); b = X @ w / T; a = MX @ w / T
    gam = K.T @ b; q = K @ h; bh = HtH_inv @ h
    M = np.eye(T) - K @ H.T; MXG = MX @ Gi; R = np.eye(T) - MXG @ X.T / T
    sidx = np.arange(T)
    dMb = np.zeros((T, T)); Jq = np.zeros((T, T))
    for c, f in enumerate(Hfilt):
        if f is None:
            continue
        g = conv_filter(f, psi, T); Dc = toe(g, T)
        dh = np.where(T - sidx >= 0, g[np.clip(T - sidx, 0, T)], 0.0)
        dMb -= gam[c] * (M @ Dc) + np.outer(K[:, c], a @ Dc)
        Jq += bh[c] * (M @ Dc) - np.outer(K[:, c], q @ Dc) + np.outer(K[:, c], dh)
    Ja = R @ dMb
    act = [(p, f) for p, f in enumerate(Xfilt) if f is not None]
    if act:
        gw = np.zeros(T + 1); Ad = np.zeros((P, T)); Sd = np.zeros((P, T))
        Mu = np.zeros((P, T)); V2 = np.zeros((P, T))
        for p, f in act:
            g = conv_filter(f, psi, T); gw += w[p] * g; Dp = toe(g, T)
            Ad[p] = a @ Dp
            Sd[p] = np.where(T - sidx >= 0, g[np.clip(T - sidx, 0, T)], 0.0)
            if standardize:
                Mu[p] = Dp.sum(0) / T
                V2[p] = 2 * (Xc[:, p] @ Dp) / T
        Ja += R @ M @ toe(gw, T) / T - MXG @ Ad / T + MXG @ (Sd - Mu) / T - MXG @ (z * w[:, None] * V2) / T
    return dict(a=a, q=q, Ja=Ja, Jq=Jq, Da=np.trace(Ja), Dq=np.trace(Jq), beta=beta, uh=Yw - H @ beta)


def differentials(o, e1, Yw, sig2):
    """d_CC, d_S, d_S2 at one origin; e1 = y_{T+1} - benchmark forecast."""
    a = o['a']; Psi = a @ a; gh = a @ Yw
    dCC = e1 ** 2 - (e1 - gh) ** 2 + sig2 * Psi
    e1S = e1 + sig2 * o['Dq']; gS = gh - sig2 * o['Da']
    dS = e1S ** 2 - (e1S - gS) ** 2 + sig2 * Psi
    dS2 = dS + sig2 ** 2 * (np.sum(o['Ja'] * o['Ja'].T) + 2 * np.sum(o['Jq'] * o['Ja'].T))
    return dCC, dS, dS2


def nw_t(d):
    n = len(d); m = d.mean(); e = d - m; L = int(math.floor(4 * (n / 100) ** (2 / 9)))
    v = e @ e / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return math.sqrt(n) * m / math.sqrt(v)


# ---------------------------------------------------------------- data
def simulate(g, m, target, rho, P, phi, innov="gauss", shift=0.0):
    eps = g.standard_normal(m) if innov == "gauss" else g.standard_t(5, m) / math.sqrt(5 / 3)
    tc = np.array([rho]) if target == "ar" else har_coefs()
    p = len(tc); y = np.zeros(m)
    for t in range(p, m):
        y[t] = tc @ y[t - p:t][::-1] + eps[t]
    Xex = np.empty((m, P)); Xex[0] = g.standard_normal(P)
    for t in range(1, m):
        Xex[t] = phi * Xex[t - 1] + math.sqrt(1 - phi ** 2) * g.standard_normal(P)
    return y + shift, Xex, eps, tc


def design_matrices(y, Xex, rows, bench, feat, P, first_lag=1):
    if bench == "ar3":
        H = np.column_stack([np.ones(len(rows))] + [y[rows - j] for j in (1, 2, 3)]); Hf = AR3_FILT
    else:
        H = np.column_stack([np.ones(len(rows)), y[rows - 1],
                             np.array([y[r - 5:r].mean() for r in rows]),
                             np.array([y[r - 22:r].mean() for r in rows])]); Hf = HAR_FILT
    if feat == "lags":
        X = np.column_stack([y[rows - first_lag - q] for q in range(P)])
        Xf = [{q + first_lag: 1.0} for q in range(P)]
    else:
        X = Xex[rows - 1]; Xf = [None] * P
    return H, Hf, X, Xf


def fitted_psi(beta, bench, T):
    return psi_ar(beta[1:] if bench == "ar3" else har_coefs(tuple(beta[1:])), T)


# ---------------------------------------------------------------- experiments
def check_jacobians():
    """Central finite differences against the analytic Jacobian (HAR, standardised own lags)."""
    T, P = 250, 25; z = P / T; g = np.random.default_rng(4); m = T + 400
    eps0 = g.standard_normal(m); c22 = har_coefs()

    def path(e):
        yy = np.zeros(m)
        for t in range(22, m):
            yy[t] = c22 @ yy[t - 22:t][::-1] + e[t]
        return yy + 1.0
    st = 200; rows = np.arange(st, st + T + 1)

    def build(e):
        y = path(e); H, Hf, X, Xf = design_matrices(y, None, rows, "har", "lags", P, first_lag=2)
        return H[:T], Hf, X[:T], Xf, X[T], H[T], y[rows[:T]]
    H, Hf, X, Xf, s, h, Yw = build(eps0)
    o = origin(H, X, s, h, Yw, z, Hf, Xf, psi_ar(c22, T), standardize=True)
    hh = 1e-6; JF = np.zeros((T, T))
    for j in range(T):
        e1 = eps0.copy(); e1[st + j] += hh; e2 = eps0.copy(); e2[st + j] -= hh
        A = [origin(*[b[k] for k in (0,)], b[2], b[4], b[5], b[6], z, Hf, Xf, psi_ar(c22, T),
                    standardize=True, needJ=False)['a'] for b in (build(e1), build(e2))]
        JF[:, j] = (A[0] - A[1]) / (2 * hh)
    err = float(np.abs(o['Ja'] - JF).max()); scale = float(np.abs(JF).max())
    print(f"Jacobian check (HAR, standardised lags): max|err| {err:.2e}, max|J| {scale:.2e}")
    return dict(max_err=err, max_J=scale)


def decomp(T, phi, rho=0.85, P=25, zt=1.0, ndraw=1500, seed=0):
    g = np.random.default_rng(seed); z = zt * P / T; psi = psi_ar([rho], T)
    burn = 200; m = burn + T + 4; out = []
    for _ in range(ndraw):
        y, Xex, eps, _ = simulate(g, m, "ar", rho, P, phi)
        rows = np.arange(burn + 3, burn + 3 + T + 1)
        H, Hf, X, Xf = design_matrices(y, Xex, rows, "ar3", "exog", P)
        o = origin(H[:T], X[:T], X[T], H[T], y[rows[:T]], z, Hf, Xf, psi)
        a, J = o['a'], o['Ja']; E = eps[rows[:T]]
        out.append([a @ a, (a @ E) ** 2, np.trace(J) ** 2, np.sum(J * J.T)])
    O = np.array(out); Ea = O[:, 0].mean()
    kap = O[:, 1].mean() / Ea; d2 = O[:, 2].mean() / Ea; tj = O[:, 3].mean() / Ea
    return dict(T=T, phi=phi, kappa=kap, kappa_se=O[:, 1].std() / math.sqrt(len(O)) / Ea,
                D2=d2, trJ2=tj, cross=kap - 1 - d2 - tj)


def exact(target, bench, feat, ndraw, rho=0.85, T=250, P=25, zt=1.0, phi=0.95, innov="gauss", seed=0):
    """Oracle means of d_CC, d_S, d_S2 with the forecast-row innovation integrated out."""
    g = np.random.default_rng(seed); z = zt * P / T
    burn, L = 300, 60; m = burn + L + T + 1; out = []
    for _ in range(ndraw):
        y, Xex, eps, tc = simulate(g, m, target, rho, P, phi, innov)
        psi = psi_ar(tc, T)
        rows = np.arange(burn + L, burn + L + T + 1)
        H, Hf, X, Xf = design_matrices(y, Xex, rows, bench, feat, P)
        Hw, Xw, Yw = H[:T], X[:T], y[rows[:T]]
        o = origin(Hw, Xw, X[T], H[T], Yw, z, Hf, Xf, psi)
        beta_true = np.linalg.lstsq(Hw, Yw - eps[rows[:T]], rcond=None)[0]
        e1 = -(H[T] @ o['beta'] - H[T] @ beta_true)          # = -q'E
        dCC, dS, dS2 = differentials(o, e1, Yw, 1.0)
        a = o['a']
        out.append([a @ a, dCC, dS, dS2, (a @ Yw) ** 2, np.sum(o['Ja'] * o['Ja'].T)])
    O = np.array(out); Ea = O[:, 0].mean()
    r = {nm: (O[:, j].mean() / Ea, O[:, j].std() / math.sqrt(len(O)) / Ea)
         for j, nm in [(1, "E dCC"), (2, "E dS"), (3, "E dS2")]}
    r.update(kappa_a=O[:, 4].mean() / Ea, trJa2=O[:, 5].mean() / Ea)
    return r


def size_rep(g, target, bench, feat, T=250, P=25, zt=1.0, rho=0.85, n=300, phi=0.95,
             innov="gauss", standardize=False, first_lag=1, kappa_every=10):
    z = zt * P / T; m = n + T + 160
    y, Xex, eps, tc = simulate(g, m, target, rho, P, phi, innov, shift=1.0 if standardize else 0.0)
    Lb = P + 30; ra = np.arange(Lb, m)
    H, Hf, X, Xf = design_matrices(y, Xex, ra, bench, feat, P, first_lag)
    Y = y[ra]; psiT = psi_ar(tc, T)
    D = [[], [], []]; A2 = []; U2 = []; SP = []
    for i in range(n):
        Hw, Xw, Yw = H[i:i + T], X[i:i + T], Y[i:i + T]
        be = np.linalg.lstsq(Hw, Yw, rcond=None)[0]; uh = Yw - Hw @ be
        sig2 = uh @ uh / (T - Hw.shape[1])
        o = origin(Hw, Xw, X[i + T], H[i + T], Yw, z, Hf, Xf, fitted_psi(be, bench, T), standardize)
        for k, v in enumerate(differentials(o, Y[i + T] - H[i + T] @ be, Yw, sig2)):
            D[k].append(v)
        if i % kappa_every == 0:
            ot = origin(Hw, Xw, X[i + T], H[i + T], Yw, z, Hf, Xf, psiT, standardize)
            aE = ot['a'] @ eps[Lb + i:Lb + i + T]
            A2.append(aE ** 2); U2.append((aE - ot['Da']) ** 2); SP.append(ot['a'] @ ot['a'])
    t = [nw_t(np.array(x)) for x in D]
    return t + [np.mean(A2) / np.mean(SP), np.mean(U2) / np.mean(SP)]


def size(label, reps, **kw):
    g = np.random.default_rng(zlib.crc32(label.encode()))
    R = np.array([size_rep(g, **kw) for _ in range(reps)])
    out = {nm: dict(s5=float(np.mean(R[:, j] > 1.645)), s10=float(np.mean(R[:, j] > 1.2816)),
                    mean=float(R[:, j].mean()), sd=float(R[:, j].std()))
           for j, nm in enumerate(["dCC", "dS", "dS2"])}
    out.update(reps=reps, kappa_a=float(R[:, 3].mean()), kappa_u=float(R[:, 4].mean()))
    return out


SIZE_DESIGNS = [
    ("AR rho=0 | AR(3) | exog", 150, dict(target="ar", bench="ar3", feat="exog", rho=0.0)),
    ("AR rho=0.5 | AR(3) | exog", 150, dict(target="ar", bench="ar3", feat="exog", rho=0.5)),
    ("AR rho=0.85 | AR(3) | exog", 150, dict(target="ar", bench="ar3", feat="exog", rho=0.85)),
    ("AR rho=0.95 | AR(3) | exog", 150, dict(target="ar", bench="ar3", feat="exog", rho=0.95)),
    ("AR rho=0.85 | AR(3) | exog | T=125", 150, dict(target="ar", bench="ar3", feat="exog", T=125)),
    ("AR rho=0.85 | AR(3) | exog | T=500", 80, dict(target="ar", bench="ar3", feat="exog", T=500)),
    ("AR rho=0.85 | AR(3) | exog | t5", 150, dict(target="ar", bench="ar3", feat="exog", innov="t5")),
    ("HAR | HAR | exog", 150, dict(target="har", bench="har", feat="exog")),
    ("AR rho=0.85 | AR(3) | lags", 100, dict(target="ar", bench="ar3", feat="lags")),
    ("HAR | HAR | lags", 100, dict(target="har", bench="har", feat="lags")),
    ("HAR | HAR | lags | t5", 100, dict(target="har", bench="har", feat="lags", innov="t5")),
    ("HAR application | standardised lags 2..26", 100,
     dict(target="har", bench="har", feat="lags", standardize=True, first_lag=2)),
]

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("check", "all"):
        json.dump(check_jacobians(), open(f"{OUT}/jacobian_check.json", "w"), indent=1)
    if what in ("decomp", "all"):
        res = [decomp(T, phi, seed=zlib.crc32(f"{T}-{phi}".encode()), ndraw=1500 if T < 500 else 800)
               for T, phi in [(250, 0.0), (250, 0.5), (125, 0.95), (250, 0.95), (500, 0.95)]]
        json.dump(res, open(f"{OUT}/kappa_decomposition.json", "w"), indent=1)
    if what in ("exact", "all"):
        res = {}
        for lab, args, kw, nd in [("mixed AR .85", ("ar", "ar3", "exog"), {}, 2000),
                                  ("mixed AR .95", ("ar", "ar3", "exog"), dict(rho=0.95), 2000),
                                  ("mixed AR .85 t5", ("ar", "ar3", "exog"), dict(innov="t5"), 2000),
                                  ("HAR own-lag", ("har", "har", "lags"), {}, 1000),
                                  ("HAR own-lag t5", ("har", "har", "lags"), dict(innov="t5"), 1000)]:
            res[lab] = exact(*args, nd, seed=zlib.crc32(lab.encode()), **kw); print(lab, res[lab])
        json.dump(res, open(f"{OUT}/exactness.json", "w"), indent=1)
    if what in ("size", "all"):
        res = {}
        for lab, reps, kw in SIZE_DESIGNS:
            t0 = time.time(); res[lab] = size(lab, reps, **kw)
            print(lab, res[lab], f"{time.time() - t0:.0f}s", flush=True)
            json.dump(res, open(f"{OUT}/size_all.json", "w"), indent=1)
