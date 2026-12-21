"""Paper 2, Section 5: size of the application's procedure under a sharp null calibrated to SPY.

The data-generating process is fitted to the same Risk Lab and FRED series as p2_application.py:
  target   y_t = b0 + bd y_{t-1} + bw ybar5 + bm ybar22 + eps_t   (full-sample HAR OLS on SPY log RV)
  eps      'garch': GARCH(1,1) fitted by Gaussian QMLE to the HAR residuals, driven by resampled
           standardised residuals;  'homo': iid Gaussian with the residual variance
  est      x_k = y + eta_k, eta_k,t = c_k + rho_k eta_k,t-1 + a_k eps_t + u_k,t, with (c, rho, a) fitted to
           SPY's (log estimator k - log target) and the u-vector resampled jointly from its residuals
  vix      v_t = c + phi v_{t-1} + g0 y_t + g1 y_{t-1} + nu_t, fitted to log VIX variance, nu resampled
The HAR is the conditional mean of y given everything observed, so every enlargement has no incremental
signal: the sharp null holds exactly.  Each replication runs p2_application.run_arrays unchanged
(version 2: responses from the pilot, T = 250, pilot m = 500, ztilde = 1 or pilot-tuned) on a simulated
path of the same length as the SPY sample, and saves the per-origin series (float32) beside the summary,
so that any studentisation can be recomputed.  Seeds and designs are those of version 1
(p2_calib_v1.py), so the two versions are paired path by path.

Usage (inside the folder that holds this file and p2_application.py):
  python p2_calib.py calibrate            -> $P2_CALIB_OUT/calibration.json, calibration.npz
  python p2_calib.py worker WID           -> runs unclaimed replications until none is left
  python p2_calib.py reset                -> removes claims that have no result (after an interrupted run)
Results: $P2_CALIB_OUT/<job>/rep_<r>.json, one per replication.  Seeds: default_rng([crc32(label), r]).
"""
import os, sys, json, time, zlib
import numpy as np
import pandas as pd
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
app = SourceFileLoader('p2_application', f'{HERE}/p2_application.py').load_module()
OUT = os.environ.get('P2_CALIB_OUT', os.path.join('output', 'calib_v2'))
N_DAYS = 7711                    # length of the SPY sample
BURN = 1000
ZT, M = 1.0, 500
JOBS_V2 = {                       # version-2 runs (no d^tau); kept on disk, no longer extended
    'lags25': ('lags', 25, 'garch', 42), 'lags99': ('lags', 99, 'garch', 42), 'est': ('est', 25, 'garch', 42),
    'vix': ('vix', 5, 'garch', 42), 'est_homo': ('est', 25, 'homo', 42), 'vix_homo': ('vix', 5, 'homo', 42),
    'lags25_homo': ('lags', 25, 'homo', 42), 'lags99_cv': ('lags', 99, 'garch', 41, 'cv'),
    'lat_lags25': ('lags', 25, 'latent', 12), 'lat_lags99': ('lags', 99, 'latent', 10),
}
JOBS = {                          # version 3 (d^tau): name: (enlargement, P, innovations, replications[, ztilde])
    # GARCH(1,1) driven by standardised Student-t shocks (nu matched to the kurtosis of the SPY standardised
    # residuals): a continuous innovation density, so the Stein-kernel theorem applies literally
    'lags25_t': ('lags', 25, 'garch_t', 100),
    'lags99_t': ('lags', 99, 'garch_t', 100),
    'est_t': ('est', 25, 'garch_t', 100),
    'vix_t': ('vix', 5, 'garch_t', 100),
    # misspecified responses: the features follow richer, nonlinear equations (calibrate_mis), while the procedure
    # still estimates the linear ARX projection of Section S1; the sharp null holds as before
    'est_m_t': ('est', 25, 'garch_t', 100),
    'vix_m_t': ('vix', 5, 'garch_t', 100),
    # misspecified volatility: the innovations follow the two-component GARCH of Engle and Lee fitted to the same
    # residuals, driven by that model's own standardised residuals (skewed, kurtosis about 4; calibrate_comp), while
    # the procedure still fits a GARCH(1,1) with symmetric Student-t shocks; the sharp null holds as before
    'est_c_t': ('est', 25, 'comp_emp', 100),
    'vix_c_t': ('vix', 5, 'comp_emp', 100),
    # same paths as the version-2 jobs of the same label (seed = label), with d^tau added
    'lags25_homo_v3': ('lags', 25, 'homo', 50),
    'est_homo_v3': ('est', 25, 'homo', 50),
    'vix_homo_v3': ('vix', 5, 'homo', 50),
    'lat_lags25_v3': ('lags', 25, 'latent', 50),
    'lat_lags99_v3': ('lags', 99, 'latent', 50),
    'lags25_v3': ('lags', 25, 'garch', 50),            # resampled residuals: no density (robustness)
    'lags99_v3': ('lags', 99, 'garch', 50),
    'est_v3': ('est', 25, 'garch', 50),
    'vix_v3': ('vix', 5, 'garch', 50),
    'lags99_cv_v3': ('lags', 99, 'garch', 50, 'cv'),   # pilot-tuned penalty
}
LABELS = {'lags99_cv': 'lags99', 'lat_lags25': 'lat', 'lat_lags99': 'lat', 'lat_lags25_v3': 'lat', 'lat_lags99_v3': 'lat',
          'lags25_homo_v3': 'lags25_homo', 'est_homo_v3': 'est_homo', 'vix_homo_v3': 'vix_homo',
          'lags99_cv_v3': 'lags99', 'lags25_v3': 'lags25', 'lags99_v3': 'lags99', 'est_v3': 'est', 'vix_v3': 'vix'}
PRIORITY = ['lags25_t', 'lags99_t', 'est_t', 'vix_t']      # run first, in full
MIS = {'est_m_t', 'vix_m_t'}                              # designs with misspecified responses



# ------------------------------------------------------------------ calibration
def har_rows(y):
    t = np.arange(22, len(y))
    H = np.column_stack([np.ones(len(t)), y[t - 1], [y[s - 5:s].mean() for s in t], [y[s - 22:s].mean() for s in t]])
    return t, H


def garch_fit(e):
    from scipy.optimize import minimize
    e = e - e.mean(); e2 = e ** 2; v0 = e.var()

    def filt(om, al, be):
        h = np.empty_like(e); h[0] = v0
        for s in range(1, len(e)):
            h[s] = om + al * e2[s - 1] + be * h[s - 1]
        return h

    def unpack(th):
        al = 1 / (1 + np.exp(-th[1])); be = (1 - al) / (1 + np.exp(-th[2]))
        return np.exp(th[0]), al, be

    def nll(th):
        h = filt(*unpack(th))
        return 0.5 * np.sum(np.log(h) + e2 / h)
    th0 = np.array([np.log(0.05 * v0), np.log(0.1 / 0.9), np.log(0.85 / 0.05)])
    res = minimize(nll, th0, method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
    om, al, be = unpack(res.x); h = filt(om, al, be)
    return dict(omega=float(om), alpha=float(al), beta=float(be), converged=bool(res.success)), e / np.sqrt(h)


def gjr_fit(e):
    """Gaussian QMLE of h_s = omega + (alpha + gamma 1[e_{s-1} < 0]) e_{s-1}^2 + beta h_{s-1}; gamma may be negative
    (alpha + gamma >= 0), so the fit chooses the direction of the asymmetry."""
    from scipy.optimize import minimize
    e = e - e.mean(); e2 = e ** 2; neg = (e < 0).astype(float); v0 = e.var()

    def filt(om, al, ga, be):
        h = np.empty_like(e); h[0] = v0
        for s in range(1, len(e)):
            h[s] = om + (al + ga * neg[s - 1]) * e2[s - 1] + be * h[s - 1]
        return h

    def nll(th):
        om, al, ga, be = np.exp(th[0]), th[1], th[2], th[3]
        if al < 0 or al + ga < 0 or be <= 0 or al + ga / 2 + be >= 0.999:
            return 1e12
        h = filt(om, al, ga, be)
        return 0.5 * np.sum(np.log(h) + e2 / h)
    g0, _ = garch_fit(e)
    th0 = np.array([np.log(g0['omega']), g0['alpha'], 0.0, g0['beta']])
    res = minimize(nll, th0, method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-7, maxiter=8000))
    om, al, ga, be = np.exp(res.x[0]), res.x[1], res.x[2], res.x[3]; h = filt(om, al, ga, be)
    lr = 2 * (nll(np.array([np.log(g0['omega']), g0['alpha'], 0.0, g0['beta']])) - res.fun)
    return dict(omega=float(om), alpha=float(al), gamma=float(ga), beta=float(be), lr_vs_garch=float(lr),
                converged=bool(res.success)), e / np.sqrt(h)


def calibrate_gjr():
    """Asymmetric GARCH for the misspecified-volatility designs, fitted to the HAR residuals of the full sample.
    Output: calibration_gjr.json (parameters, likelihood-ratio statistic against the symmetric GARCH) and
    calibration_gjr.npz (standardised residuals, whose kurtosis sets the Student degrees of freedom)."""
    raw = app.load_risklab()
    y = app.logvar(raw['c5']).dropna()
    t, H = har_rows(y.to_numpy())
    b = np.linalg.lstsq(H, y.to_numpy()[t], rcond=None)[0]
    e = y.to_numpy()[t] - H @ b
    gj, zstd = gjr_fit(e)
    k4 = float(np.mean(zstd ** 4) / np.mean(zstd ** 2) ** 2); gj['nu'] = float(4 + 6 / (k4 - 3))
    os.makedirs(OUT, exist_ok=True)
    json.dump(gj, open(f'{OUT}/calibration_gjr.json', 'w'), indent=1)
    np.savez_compressed(f'{OUT}/calibration_gjr.npz', zstd=zstd)
    print(json.dumps(gj, indent=1))
    return gj


def comp_fit(e):
    """Gaussian QMLE of the two-component GARCH (Engle and Lee 1999):
    q_s = omega + rho q_{s-1} + phi (e_{s-1}^2 - h_{s-1}),  h_s = q_s + alpha (e_{s-1}^2 - q_{s-1}) + beta (h_{s-1} - q_{s-1})."""
    from scipy.optimize import minimize
    e = e - e.mean(); e2 = e ** 2; v0 = e.var()

    def filt(om, al, be, rho, phi):
        h = np.empty_like(e); q = np.empty_like(e); h[0] = q[0] = v0
        for s in range(1, len(e)):
            q[s] = om + rho * q[s - 1] + phi * (e2[s - 1] - h[s - 1])
            h[s] = q[s] + al * (e2[s - 1] - q[s - 1]) + be * (h[s - 1] - q[s - 1])
            if h[s] <= 0 or q[s] <= 0:
                return None
        return h

    def nll(th):
        om, al, be, rho, phi = np.exp(th[0]), th[1], th[2], th[3], th[4]
        if al < 0 or be <= 0 or al + be >= rho or rho >= 0.9999 or phi < 0:
            return 1e12
        h = filt(om, al, be, rho, phi)
        return 1e12 if h is None else 0.5 * np.sum(np.log(h) + e2 / h)
    res = minimize(nll, np.array([np.log(1e-4), 0.03, 0.5, 0.99, 0.02]), method='Nelder-Mead',
                   options=dict(maxiter=20000, xatol=1e-8, fatol=1e-8))
    om, al, be, rho, phi = np.exp(res.x[0]), *res.x[1:]
    g0, _ = garch_fit(e)
    h = filt(om, al, be, rho, phi)
    return dict(omega=float(om), alpha=float(al), beta=float(be), rho=float(rho), phi=float(phi),
                nll=float(res.fun), converged=bool(res.success)), e / np.sqrt(h)


def calibrate_comp():
    """Two-component GARCH for the misspecified-volatility designs, fitted to the HAR residuals of the full sample.
    Output: calibration_comp.json (parameters, likelihood-ratio statistic against GARCH(1,1), and the skewness and
    kurtosis of the standardised residuals) and calibration_comp.npz (the standardised residuals, which drive the
    simulated shocks)."""
    raw = app.load_risklab()
    y = app.logvar(raw['c5']).dropna()
    t, H = har_rows(y.to_numpy())
    b = np.linalg.lstsq(H, y.to_numpy()[t], rcond=None)[0]
    e = y.to_numpy()[t] - H @ b
    cp, z = comp_fit(e)
    g0, _ = garch_fit(e)
    e0 = e - e.mean(); h0 = np.empty_like(e0); h0[0] = e0.var()
    for s in range(1, len(e0)):
        h0[s] = g0['omega'] + g0['alpha'] * e0[s - 1] ** 2 + g0['beta'] * h0[s - 1]
    cp['lr_vs_garch'] = float(2 * (0.5 * np.sum(np.log(h0) + e0 ** 2 / h0) - cp['nll']))
    z = (z - z.mean()) / z.std()
    cp['skewness'] = float(np.mean(z ** 3)); cp['kurtosis'] = float(np.mean(z ** 4))
    os.makedirs(OUT, exist_ok=True)
    json.dump(cp, open(f'{OUT}/calibration_comp.json', 'w'), indent=1)
    np.savez_compressed(f'{OUT}/calibration_comp.npz', zstd=z)
    print(json.dumps(cp, indent=1))
    return cp


def calibrate():
    raw = app.load_risklab()
    y = app.logvar(raw['c5']).dropna()
    t, H = har_rows(y.to_numpy())
    b = np.linalg.lstsq(H, y.to_numpy()[t], rcond=None)[0]
    e = y.to_numpy()[t] - H @ b
    eps = y.iloc[t].copy(); eps[:] = e                       # residual series indexed by date
    g, zstd = garch_fit(e)
    cal = dict(har=b.tolist(), sigma2=float(e.var()), garch=g, n_days=len(y))
    # other estimators: eta_k = log x_k - y on its lag and eps_t
    est = {}; U = {}
    for c in app.EST_COLS:
        eta = (app.logvar(raw[c]) - y).dropna()
        d = eta.to_frame('eta').join(eta.shift(1).rename('lag')).join(eps.rename('eps')).dropna()
        Z = np.column_stack([np.ones(len(d)), d['lag'], d['eps']])
        co = np.linalg.lstsq(Z, d['eta'].to_numpy(), rcond=None)[0]
        U[c] = d['eta'] - Z @ co
        est[c] = dict(c=float(co[0]), rho=float(co[1]), a=float(co[2]), sd_u=float(U[c].std()))
    Ud = U[app.EST_COLS[0]].to_frame(app.EST_COLS[0])
    for c in app.EST_COLS[1:]:
        Ud = Ud.join(U[c].rename(c), how='inner')
    cal['est'] = est; cal['est_u_corr'] = np.corrcoef(Ud.to_numpy().T).round(3).tolist()
    # VIX: ARX on y_t and y_{t-1}
    _, yv, Xv = app.load_data('vix')
    v = Xv[:, 0]
    Zv = np.column_stack([np.ones(len(v) - 1), v[:-1], yv[1:], yv[:-1]])
    cv = np.linalg.lstsq(Zv, v[1:], rcond=None)[0]; nu = v[1:] - Zv @ cv
    cal['vix'] = dict(c=float(cv[0]), phi=float(cv[1]), g0=float(cv[2]), g1=float(cv[3]), sd_nu=float(nu.std()))
    os.makedirs(OUT, exist_ok=True)
    json.dump(cal, open(f'{OUT}/calibration.json', 'w'), indent=1)
    np.savez_compressed(f'{OUT}/calibration.npz', zstd=zstd, U=Ud.to_numpy(), nu=nu)
    print(json.dumps(cal, indent=1))
    return cal


def calibrate_mis():
    """Richer feature equations for the misspecified-response designs, fitted to the same data.
    Estimators: eta_k,t = c + r1 eta_k,t-1 + r2 eta_k,t-2 + a0 eps_t + a1 eps_t-1 + b (eps_t^2 - s2), with the
    residual vector resampled jointly as before.  Implied variance: v_t = c + f1 v_t-1 + f2 v_t-2 + g0 y_t + g1 y_t-1
    + g2 y_t-2 + k1 (eps_t^2 - s2) + k2 min(eps_t, 0).  The squared and negative-part terms make the response to the
    target's shocks nonlinear, and the second lags make the linear projection of Section S1 misspecified.
    Output: calibration_mis.json and calibration_mis.npz beside calibration.json; t-statistics of every coefficient."""
    raw = app.load_risklab()
    y = app.logvar(raw['c5']).dropna()
    t, H = har_rows(y.to_numpy())
    b = np.linalg.lstsq(H, y.to_numpy()[t], rcond=None)[0]
    eps = y.iloc[t].copy(); eps[:] = y.to_numpy()[t] - H @ b; s2 = float((eps ** 2).mean())

    def ols(Z, v):
        co = np.linalg.lstsq(Z, v, rcond=None)[0]; r = v - Z @ co
        V = np.linalg.inv(Z.T @ Z) * (r @ r) / (len(v) - Z.shape[1])
        return co, r, co / np.sqrt(np.diag(V))
    est = {}; U = {}
    for c in app.EST_COLS:
        eta = (app.logvar(raw[c]) - y).dropna()
        d = pd.concat([eta.rename('eta'), eta.shift(1).rename('l1'), eta.shift(2).rename('l2'), eps.rename('e'),
                       eps.shift(1).rename('e1')], axis=1).dropna()
        Z = np.column_stack([np.ones(len(d)), d['l1'], d['l2'], d['e'], d['e1'], d['e'] ** 2 - s2])
        co, r, tt = ols(Z, d['eta'].to_numpy()); U[c] = pd.Series(r, index=d.index)
        est[c] = dict(zip(['c', 'r1', 'r2', 'a0', 'a1', 'b'], map(float, co)), tstat=dict(zip(['c', 'r1', 'r2', 'a0', 'a1', 'b'], map(float, tt))))
    Ud = pd.concat([U[c].rename(c) for c in app.EST_COLS], axis=1, join='inner')
    dates, yv, Xv = app.load_data('vix'); v = pd.Series(Xv[:, 0], index=dates); yy = pd.Series(yv, index=dates)
    d = pd.concat([v.rename('v'), v.shift(1).rename('v1'), v.shift(2).rename('v2'), yy.rename('y0'), yy.shift(1).rename('y1'),
                   yy.shift(2).rename('y2'), eps.rename('e')], axis=1).dropna()
    Z = np.column_stack([np.ones(len(d)), d['v1'], d['v2'], d['y0'], d['y1'], d['y2'], d['e'] ** 2 - s2, np.minimum(d['e'], 0)])
    names = ['c', 'f1', 'f2', 'g0', 'g1', 'g2', 'k1', 'k2']
    co, r, tt = ols(Z, d['v'].to_numpy())
    cal = dict(s2=s2, est=est, vix=dict(zip(names, map(float, co)), tstat=dict(zip(names, map(float, tt)))))
    os.makedirs(OUT, exist_ok=True)
    json.dump(cal, open(f'{OUT}/calibration_mis.json', 'w'), indent=1)
    np.savez_compressed(f'{OUT}/calibration_mis.npz', U=Ud.to_numpy(), nu=r)
    print(json.dumps(cal, indent=1))
    return cal


def calibrate_latent():
    """Measurement error of the target.  The day-by-day difference between log RV5 (trades) and log QMLE
    (trades), after clean_risklab and from 2000 on, has variance V; I attribute half of it to the target,
    var_u = V/2, and let the error's variance fall with the level of variance, log var_u,t = c + gamma x_t,
    with gamma the slope of log squared differences on the QMLE level.  The latent log variance x_t follows
    the calibrated HAR with GARCH innovations scaled by s so that the observed target keeps the HAR residual
    variance of the data: s^2 = 1 - var_u (1 + bd^2 + bw^2/5 + bm^2/22) / sigma2."""
    raw, _ = app.clean_risklab(app.load_risklab())
    d = (app.logvar(raw['c5']) - app.logvar(raw['c2'])).dropna()['2000':]
    lev = app.logvar(raw['c2']).reindex(d.index)
    e2 = (d - d.mean()) ** 2
    gamma = float(np.polyfit(lev.to_numpy(), np.log(e2.to_numpy() + 1e-8), 1)[0])
    cal = json.load(open(f'{OUT}/calibration.json')); b0, bd, bw, bm = cal['har']
    var_u = float(d.var() / 2)
    s2 = 1 - var_u * (1 + bd ** 2 + bw ** 2 / 5 + bm ** 2 / 22) / cal['sigma2']
    lat = dict(var_u=var_u, gamma=gamma, scale2=float(s2), V=float(d.var()), n=int(len(d)))
    json.dump(lat, open(f'{OUT}/calibration_latent.json', 'w'), indent=1)
    print(lat)
    return lat


# ------------------------------------------------------------------ simulation
def load_cal():
    cal = json.load(open(f'{OUT}/calibration.json'))
    pools = dict(np.load(f'{OUT}/calibration.npz'))
    if os.path.exists(f'{OUT}/calibration_latent.json'):
        cal['latent'] = json.load(open(f'{OUT}/calibration_latent.json'))
    if os.path.exists(f'{OUT}/calibration_mis.json'):
        cal['mis'] = json.load(open(f'{OUT}/calibration_mis.json'))
        pm = np.load(f'{OUT}/calibration_mis.npz'); pools['U_mis'] = pm['U']; pools['nu_mis'] = pm['nu']
    if os.path.exists(f'{OUT}/calibration_gjr.json'):
        cal['gjr'] = json.load(open(f'{OUT}/calibration_gjr.json'))
    if os.path.exists(f'{OUT}/calibration_comp.json'):
        cal['comp'] = json.load(open(f'{OUT}/calibration_comp.json'))
        pools['zstd_comp'] = np.load(f'{OUT}/calibration_comp.npz')['zstd']
    return cal, pools


def simulate(g, cal, pools, enl, innov, n_days=N_DAYS, lam=0.0, kind='s', mis=False):
    """lam > 0 (power runs): exogenous signal mu_t = lam * sd(eps) * xi_{t-1} / sd(xi) in the target,
    xi = first column of the est feature noise U, or the vix noise nu; drawn before the target (seed streams differ
    from lam = 0, which keeps the original order)."""
    L = n_days + BURN
    if innov == 'comp_emp':                    # misspecified volatility and shock law (calibrate_comp)
        cp = cal['comp']; z = g.choice(pools['zstd_comp'], L)
        qbar = cp['omega'] / (1 - cp['rho']); h = np.empty(L); q = np.empty(L); h[0] = q[0] = qbar; eps = np.empty(L)
        for s in range(L):
            if s:
                q[s] = cp['omega'] + cp['rho'] * q[s - 1] + cp['phi'] * (eps[s - 1] ** 2 - h[s - 1])
                h[s] = max(q[s] + cp['alpha'] * (eps[s - 1] ** 2 - q[s - 1]) + cp['beta'] * (h[s - 1] - q[s - 1]), 1e-8 * qbar)
            eps[s] = np.sqrt(h[s]) * z[s]
    elif innov == 'gjr_t':                     # misspecified volatility (calibrate_gjr)
        gp = cal['gjr']; nu = gp['nu']
        z = g.standard_t(nu, L) / np.sqrt(nu / (nu - 2))
        h = np.empty(L); h[0] = gp['omega'] / (1 - gp['alpha'] - gp['gamma'] / 2 - gp['beta']); eps = np.empty(L)
        for s in range(L):
            if s:
                h[s] = gp['omega'] + (gp['alpha'] + gp['gamma'] * (eps[s - 1] < 0)) * eps[s - 1] ** 2 + gp['beta'] * h[s - 1]
            eps[s] = np.sqrt(h[s]) * z[s]
    elif innov in ('garch', 'latent', 'garch_t'):
        gp = cal['garch']
        if innov == 'garch_t':
            zs = pools['zstd']; k4 = np.mean(zs ** 4) / np.mean(zs ** 2) ** 2; nu = 4 + 6 / (k4 - 3)
            z = g.standard_t(nu, L) / np.sqrt(nu / (nu - 2))
        else:
            z = g.choice(pools['zstd'], L)
        h = np.empty(L); h[0] = gp['omega'] / (1 - gp['alpha'] - gp['beta']); eps = np.empty(L)
        for s in range(L):
            if s:
                h[s] = gp['omega'] + gp['alpha'] * eps[s - 1] ** 2 + gp['beta'] * h[s - 1]
            eps[s] = np.sqrt(h[s]) * z[s]
        if innov == 'latent':
            eps = eps * np.sqrt(cal['latent']['scale2'])
    else:
        eps = np.sqrt(cal['sigma2']) * g.standard_normal(L)
    mu = np.zeros(L); Uu = nuv = None
    if lam > 0:
        if enl == 'est':
            Uu = pools['U'][g.integers(0, len(pools['U']), L)]; xi = Uu[:, 0]
        elif enl == 'vix':
            nuv = g.choice(pools['nu'], L); xi = nuv
        else:
            raise ValueError('no exogenous feature noise in this design')
        sde = np.sqrt(cal['garch']['omega'] / (1 - cal['garch']['alpha'] - cal['garch']['beta'])) if innov in ('garch', 'latent', 'garch_t') else np.sqrt(cal['sigma2'])
        if kind == 'f':                       # 16 Dec 22:00: the feature's own noise-driven component, visible in its level
            rho = cal['est'][app.EST_COLS[0]]['rho'] if enl == 'est' else cal['vix']['phi']
            xf = np.empty(L); xf[0] = xi[0]
            for s_ in range(1, L): xf[s_] = rho * xf[s_ - 1] + xi[s_]
            xi = xf
        xs = (xi - xi.mean()) / xi.std(); mu[1:] = lam * sde * xs[:-1]
    b0, bd, bw, bm = cal['har']
    y = np.full(L, b0 / (1 - bd - bw - bm))
    for s in range(22, L):
        y[s] = b0 + bd * y[s - 1] + bw * y[s - 5:s].mean() + bm * y[s - 22:s].mean() + mu[s] + eps[s]
    if innov == 'latent':                      # observed target = latent log variance + measurement error
        lp = cal['latent']; v = np.exp(lp['gamma'] * (y - y.mean())); v *= lp['var_u'] / v.mean()
        y = y + np.sqrt(v) * g.standard_normal(L)
    Xr = None
    if mis:                                    # misspecified-response designs (calibrate_mis); lam = 0 only
        cm = cal['mis']; s2 = cm['s2']; e2 = eps ** 2 - s2
        if enl == 'est':
            Um = pools['U_mis'][g.integers(0, len(pools['U_mis']), L)]; Xr = np.empty((L, len(app.EST_COLS)))
            for k, c in enumerate(app.EST_COLS):
                p = cm['est'][c]; eta = np.full(L, p['c'] / (1 - p['r1'] - p['r2']))
                for s_ in range(2, L):
                    eta[s_] = (p['c'] + p['r1'] * eta[s_ - 1] + p['r2'] * eta[s_ - 2] + p['a0'] * eps[s_] + p['a1'] * eps[s_ - 1]
                               + p['b'] * e2[s_] + Um[s_, k])
                Xr[:, k] = y + eta
        else:
            p = cm['vix']; nu = g.choice(pools['nu_mis'], L); v = np.full(L, (p['c'] + (p['g0'] + p['g1'] + p['g2']) * y.mean()) / (1 - p['f1'] - p['f2']))
            for s_ in range(2, L):
                v[s_] = (p['c'] + p['f1'] * v[s_ - 1] + p['f2'] * v[s_ - 2] + p['g0'] * y[s_] + p['g1'] * y[s_ - 1] + p['g2'] * y[s_ - 2]
                         + p['k1'] * e2[s_] + p['k2'] * min(eps[s_], 0.0) + nu[s_])
            Xr = v[:, None]
        return y[BURN:], Xr[BURN:]
    if enl == 'est':
        if Uu is None:
            Uu = pools['U'][g.integers(0, len(pools['U']), L)]
        Xr = np.empty((L, len(app.EST_COLS)))
        for k, c in enumerate(app.EST_COLS):
            p = cal['est'][c]; eta = np.empty(L); eta[0] = p['c'] / (1 - p['rho'])
            for s in range(1, L):
                eta[s] = p['c'] + p['rho'] * eta[s - 1] + p['a'] * eps[s] + Uu[s, k]
            Xr[:, k] = y + eta
    elif enl == 'vix':
        p = cal['vix']; nu = g.choice(pools['nu'], L) if nuv is None else nuv; v = np.empty(L)
        v[0] = (p['c'] + (p['g0'] + p['g1']) * y[0]) / (1 - p['phi'])
        for s in range(1, L):
            v[s] = p['c'] + p['phi'] * v[s - 1] + p['g0'] * y[s] + p['g1'] * y[s - 1] + nu[s]
        Xr = v[:, None]
    return y[BURN:], None if Xr is None else Xr[BURN:]


def one_rep(job, r, cal, pools):
    enl, P, innov, _ = JOBS[job][:4]
    zt = JOBS[job][4] if len(JOBS[job]) > 4 else ZT
    label = LABELS.get(job, job)                             # paired paths across designs
    g = np.random.default_rng([zlib.crc32(f'p2|calib|{label}'.encode()), r])
    y, Xr = simulate(g, cal, pools, enl, innov)
    out, S = app.run_arrays(enl, y, Xr, zt, M, P, verbose=False)
    out.update(job=job, rep=r, innov=innov)
    return out, S


def queue():
    q = []
    for group in (PRIORITY, [j for j in JOBS if j not in PRIORITY]):
        for r in range(max(JOBS[j][3] for j in group)):
            for job in group:
                if r < JOBS[job][3]:
                    q.append((job, r))
    return q


def worker(wid):
    cal, pools = load_cal()
    for job, r in queue():
        d = f'{OUT}/{job}'; os.makedirs(d, exist_ok=True)
        res, claim = f'{d}/rep_{r:03d}.json', f'{d}/rep_{r:03d}.claim'
        if os.path.exists(res):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time(); out, S = one_rep(job, r, cal, pools)
        np.savez_compressed(f'{d}/rep_{r:03d}.npz', **S)
        json.dump(out, open(res + '.tmp', 'w')); os.replace(res + '.tmp', res)
        tt = out['t']
        print(f'worker {wid}: {job} rep {r} {time.time() - t0:.0f}s t(dS2)={tt.get("dS2_fbm", tt["dS2_fb"]):.2f} '
              f't(dT)={tt.get("dT_fbm", float("nan")):.2f}', flush=True)


def reset():
    n = 0
    for job in JOBS:
        d = f'{OUT}/{job}'
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith('.claim') and not os.path.exists(f'{d}/{f[:-6]}.json'):
                os.remove(f'{d}/{f}'); n += 1
    print(f'removed {n} stale claims')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'calibrate_mis':
        calibrate_mis(); sys.exit()
    if cmd == 'calibrate_gjr':
        calibrate_gjr(); sys.exit()
    if cmd == 'calibrate_comp':
        calibrate_comp(); sys.exit()
    if cmd == 'calibrate':
        calibrate()
    elif cmd == 'worker':
        worker(sys.argv[2])
    elif cmd == 'reset':
        reset()
    elif cmd == 'latent':
        calibrate_latent()
