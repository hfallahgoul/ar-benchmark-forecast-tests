"""Paper 2, Section 5: the realised-variance illustration with the Stein-corrected test (version 2).

Data choices follow the original replication package (rv_application.py, rv_cross_multiest.py):
  asset   SPY, Risk Lab id 84398, file data/risklab_84398.txt (six header lines, then ID, date, c2..c11)
  target  c5 (five-minute subsampled realised volatility from trades), log daily variance log(v^2/252)
  others  c2, c6, c7, c10, c11 (QMLE and subsampled RV, trades and mid-quotes); c3, c8 are integer
          codes and c4, c9 standard errors, so they are excluded; zeros are missing values
  VIX     data/VIXCLS.csv (FRED), log((VIX/100)^2/252), carried forward to the Risk Lab calendar
Benchmark: HAR on a rolling window of T = 250 days.  Enlargements:
  lags    lags 2..P+1 of the target (P = 25 main; 9, 49, 99 also), linear filters of the past
  est     lags 1..5 of each of the five other estimators (P = 25)
  vix     lags 1..5 of log VIX variance (P = 5)
All features standardised with the window's moments; ridge penalty z = ztilde * P / T, or, with
ztilde = 'cv', chosen by blocked cross-validation on the pilot sample (re-tuned every CV_EVERY origins).

Everything estimated outside the window comes from a rolling pilot: the m days that end just before
each training window.  The pilot gives sigma^2 and the HAR impulse response and, in version 2, the
feature responses (ARX projection of each feature on the target, RESP = 'pilot'); their influence is
added to the standard error.  RESP = 'window' reproduces version 1 (responses estimated in the window).

Statistics per origin: d^NC (window sigma^2), d^S, d^S2 (homoskedastic credit) and d^S2_hc, which
replaces sigma^2 by the squared pilot-HAR residuals of the window rows (heteroskedastic credit
(a+2q)' Sigma a and Sigma-weighted traces, Section 2.4).  Studentisation of the augmented series
d_t + G' zeta_t: Bartlett with b = n^{1/4} and 25, rectangular with lags 0..T, and Bartlett with
b = 2T judged against fixed-b critical values (FIXEDB_CV, from p2_fixedb.py).

Usage: python p2_application.py ENL ZTILDE M [P] [RESP] [TARGET]   e.g. python p2_application.py lags 1 500 25
       TARGET defaults to c5; with c2 (QMLE from trades) the 'est' enlargement uses the other five measures.
Data cleaning: clean_risklab() (failed QMLE fits of 1996-97 only).
       ZTILDE may be 'cv'.
Output: $P2_APP_OUT/app_<enl>_P<P>_z<ztilde>_m<m>[_win].json (summary) and .npz (per-origin series).
"""
import os, sys, json, math, time
import numpy as np
import pandas as pd
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('P2_ROOT', os.path.dirname(HERE))      # repository root; data in ROOT/data
LTD = HERE
os.environ.setdefault('LT_OUT', os.path.join(os.environ.get('TMPDIR', '/tmp'), 'lt_stein'))
lt = SourceFileLoader('lt_stein_sims', f'{LTD}/lt_stein_sims.py').load_module()
sys.path.insert(0, LTD)
import lt_core as lc          # noqa: E402
import lt_designs as ld       # noqa: E402

OUT = os.environ.get('P2_APP_OUT', 'app_results')
T = 250
EST_COLS = ['c2', 'c6', 'c7', 'c10', 'c11']
M_MAX = 800                    # common evaluation sample for every pilot length
CV_GRID = np.logspace(-2, 3, 11)
CV_EVERY = 25
N_GSUB = 300                   # origins used to estimate the response part of G
_fb = os.environ.get('P2_FIXEDB_JSON') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixedb_cv.json')
FIXEDB_CV = json.load(open(_fb)) if os.path.exists(_fb) else {}   # from p2_fixedb.py


def load_risklab(path=f'{ROOT}/data/risklab_84398.txt'):
    lines = open(path).read().strip().split('\n')
    A = np.array([[float(v) for v in ln.split()] for ln in lines[6:]])
    df = pd.DataFrame(A[:, 2:], columns=[f'c{i}' for i in range(2, A.shape[1])],
                      index=pd.to_datetime(A[:, 1].astype(int).astype(str), format='%Y%m%d'))
    return df[~df.index.duplicated(keep='first')].sort_index()


def logvar(v):
    v = pd.to_numeric(v, errors='coerce').replace(0.0, np.nan)
    return np.log(v ** 2 / 252.0)


ALL_COLS = ['c2', 'c5', 'c6', 'c7', 'c10', 'c11']
QMLE_SE = {'c2': 'c4', 'c7': 'c9'}   # QMLE (trades, quotes) and their reported standard errors


def clean_risklab(raw):
    """A QMLE value is treated as missing, and replaced by the previous day's value, when its own reported
    standard error exceeds ten times the estimate AND its log lies more than 2 from the median log of the
    four subsampled realised variances on that day.  This removes the failed fits of 1996-97 (estimates
    near zero with standard errors in the tens); no other value is changed."""
    raw = raw.copy(); flags = {}
    sub = np.log(raw[['c5', 'c6', 'c10', 'c11']].replace(0.0, np.nan)).median(axis=1)
    for c, s in QMLE_SE.items():
        f = (raw[s] > 10 * raw[c]) & ((np.log(raw[c].replace(0.0, np.nan)) - sub).abs() > 2)
        flags[c] = [d.strftime('%Y-%m-%d') for d in raw.index[f]]
        raw.loc[f, c] = np.nan; raw[c] = raw[c].ffill()
    return raw, flags


def load_data(enl, target='c5'):
    raw, _ = clean_risklab(load_risklab())
    frame = pd.DataFrame({'y': logvar(raw[target])})
    if enl == 'est':
        for c in [c for c in ALL_COLS if c != target] if target != 'c5' else EST_COLS:
            frame[c] = logvar(raw[c])
    if enl == 'vix':
        vx = pd.read_csv(f'{ROOT}/data/VIXCLS.csv', na_values=['.', ''])
        vx = pd.Series(vx['VIXCLS'].to_numpy(float), index=pd.to_datetime(vx['observation_date']))
        vx = vx.dropna().reindex(frame.index.union(vx.index)).ffill().reindex(frame.index)
        frame['vix'] = np.log((vx / 100.0) ** 2 / 252.0)
    frame = frame.dropna()
    y = frame['y'].to_numpy()
    Xr = frame.drop(columns='y').to_numpy() if enl != 'lags' else None
    return frame.index, y, Xr


# ------------------------------------------------------------------ long-run variance and t-statistics
def lrv(x, b, kernel='bartlett'):
    """Long-run variance of x (centred, denominator n); Bartlett weight 1 - h/(b+1)."""
    u = np.asarray(x, float) - np.mean(x); n = len(u)
    m = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(u, m); ac = np.fft.irfft(f * np.conj(f), m)[:b + 1] / n
    h = np.arange(1, b + 1)
    w = np.ones(b) if kernel == 'rectangular' else 1 - h / (b + 1.0)
    return float(ac[0] + 2 * np.sum(w * ac[1:]))


def lrv_sum(w, b):
    """Uncentred Bartlett sum  sum_i w_i^2 + 2 sum_(h<=b) (1 - h/(b+1)) sum_i w_i w_(i+h); PSD for every w."""
    w = np.asarray(w, float); L = len(w); m = 1 << int(np.ceil(np.log2(2 * L)))
    f = np.fft.rfft(w, m); ac = np.fft.irfft(f * np.conj(f), m)[:b + 1]
    h = np.arange(1, b + 1)
    return float(ac[0] + 2 * np.sum((1 - h / (b + 1.0)) * ac[1:]))


def tstat(d, aug, b, kernel='bartlett'):
    v = lrv(aug, b, kernel)
    return float(np.mean(d) / np.sqrt(v / len(d))) if v > 0 else float('nan')


def nw_t(x, L):
    return tstat(x, x, L)


def fixedb_cv(b_over_n, which='two'):
    if not FIXEDB_CV:
        return float('nan')
    return float(np.interp(b_over_n, FIXEDB_CV['b_over_n'], FIXEDB_CV[which]))


# ------------------------------------------------------------------ responses (ARX projection)
def arx_rows(x, y, rows):
    return np.column_stack([np.ones(len(rows)), x[rows - 1], y[rows], y[rows - 1],
                            np.array([y[r - 5:r].mean() for r in rows]),
                            np.array([y[r - 22:r].mean() for r in rows])])


def resp_from_coef(c, psi, T):
    pi = {0: c[2], 1: c[3]}
    for l in range(1, 6):
        pi[l] = pi.get(l, 0) + c[4] / 5
    for l in range(1, 23):
        pi[l] = pi.get(l, 0) + c[5] / 22
    return lc.arx_response(c[1], pi, psi, T)


# ------------------------------------------------------------------ penalty by cross-validation on the pilot
def cv_penalty(Hp, Xp, Yp, P, folds=5):
    m = len(Yp); edges = np.linspace(0, m, folds + 1).astype(int); best, bz = np.inf, None
    for zt in CV_GRID:
        z = zt * P / T; sse = 0.0
        for f in range(folds):
            te = np.arange(edges[f], edges[f + 1]); tr = np.setdiff1d(np.arange(m), te)
            H, X, Y = Hp[tr], Xp[tr], Yp[tr]; n = len(tr)
            HtHi = np.linalg.inv(H.T @ H); K = H @ HtHi; be = HtHi @ (H.T @ Y)
            mu = X.mean(0); sd2 = ((X - mu) ** 2).mean(0)
            MX = X - K @ (H.T @ X)
            gam = np.linalg.solve(MX.T @ MX / n + z * np.diag(sd2), MX.T @ (Y - H @ be) / n)
            pred = Hp[te] @ be + (Xp[te] - mu) @ gam
            sse += np.sum((Yp[te] - pred) ** 2)
        if sse < best:
            best, bz = sse, zt
    return bz


# ------------------------------------------------------------------ the differentials
def differentials_hc(o, e1, Yw, w):
    """d^S2 with the heteroskedastic credit: sigma^2 replaced by the weights w_s on the window rows."""
    a, q, Ja, Jq = o['a'], o['q'], o['Ja'], o['Jq']; gh = a @ Yw
    e1S = e1 + np.sum(w * np.diag(Jq)); gS = gh - np.sum(w * np.diag(Ja))
    WJa = w[:, None] * Ja; WJq = w[:, None] * Jq
    return e1S ** 2 - (e1S - gS) ** 2 + np.sum(w * a * (a + 2 * q)) \
        + np.sum(WJa * WJa.T) + 2 * np.sum(WJq * WJa.T)


# ------------------------------------------------------------------ predictable volatility and Stein kernel (d^tau)
GARCH_EVERY = 25               # the pilot GARCH(1,1) is refitted every GARCH_EVERY origins


def garch_fit(e):
    """Gaussian QMLE of a GARCH(1,1) on the residual series e; returns (omega, alpha, beta)."""
    from scipy.optimize import minimize
    e = e - e.mean(); e2 = e ** 2; v0 = e.var()

    def filt(om, al, be):
        hh = np.empty_like(e); hh[0] = v0
        for t_ in range(1, len(e)):
            hh[t_] = om + al * e2[t_ - 1] + be * hh[t_ - 1]
        return hh

    def unpack(th):
        al = 1 / (1 + np.exp(-th[1])); be = (1 - al) / (1 + np.exp(-th[2]))
        return np.exp(th[0]), al, be

    def nll(th):
        hh = filt(*unpack(th))
        return 0.5 * np.sum(np.log(hh) + e2 / hh)
    th0 = np.array([np.log(0.05 * v0), np.log(0.1 / 0.9), np.log(0.85 / 0.05)])
    res = minimize(nll, th0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-5, maxiter=2000))
    return unpack(res.x)


def garch_filter(e, om, al, be, h0):
    hh = np.empty(len(e)); hh[0] = h0
    for t_ in range(1, len(e)):
        hh[t_] = om + al * e[t_ - 1] ** 2 + be * hh[t_ - 1]
    return hh


def garch_jac(eps_w, h_w, al, be):
    """Lam[r, s] = d eps_r / d u_s and Gam[r, s] = d sigma_r / d u_s for a GARCH(1,1) path on the window,
    u_s = eps_s / sigma_s; vectorised over s (columns)."""
    Tn = len(eps_w); sig = np.sqrt(h_w)
    Lam = np.zeros((Tn, Tn)); Gam = np.zeros((Tn, Tn)); dh = np.zeros(Tn)
    for r in range(Tn):
        if r:
            dh = 2 * al * eps_w[r - 1] * Lam[r - 1] + be * dh
            dh[r:] = 0.0
        Gam[r] = dh / (2 * sig[r]); Lam[r] = eps_w[r] / sig[r] * Gam[r]; Lam[r, r] = sig[r]
    return Lam, Gam


def tau_t(u, nu):
    """Stein kernel of the standardised Student t_nu: E[u g(u)] = E[tau(u) g'(u)]."""
    if not np.isfinite(nu):
        return np.ones_like(u)
    c2 = nu / (nu - 2.0)
    return (c2 * u ** 2 + nu) / (nu - 1.0) / c2


def nu_from_kurtosis(z):
    k = np.mean(z ** 4) / np.mean(z ** 2) ** 2
    return np.inf if k <= 3.05 else float(np.clip(4 + 6 / (k - 3), 4.5, 200.0))


def kappa_from_kurtosis(z):
    """Untruncated kappa = 1/(nu-1) = k/(3k+6), k the sample excess kurtosis (eq:taukappa); smooth at kappa = 0."""
    k = np.mean(z ** 4) / np.mean(z ** 2) ** 2 - 3.0
    return float(k / (3.0 * k + 6.0))


def nu_of_kappa(kap):
    """nu with tau_nu(x) = 1 + kappa (x^2 - 1): nu = 1 + 1/kappa (inf at 0; below 1 for kappa < 0, where tau_t
    still evaluates 1 + kappa (x^2 - 1) exactly)."""
    return np.inf if kap == 0 else 1.0 + 1.0 / kap


def kappa_influence(zz, D, Zg):
    """Influence of kappa-hat = k/(3k+6) with the GARCH QMLE estimated first: dk = d m4 - 2 m4 d m2 at m2 = 1,
    d z^2/d theta_g = -z^2 D, d z^4/d theta_g = -2 z^4 D."""
    z2 = zz ** 2; m2 = z2.mean(); m4 = np.mean(z2 ** 2) / m2 ** 2; k = m4 - 3.0
    psi = (z2 ** 2 - m4) - 2 * m4 * (z2 - 1.0)
    Hkg = np.mean((-2 * z2 ** 2)[:, None] * D, 0) - 2 * m4 * np.mean((-z2)[:, None] * D, 0)
    return 6.0 / (3 * k + 6) ** 2 * (psi + Zg @ Hkg)


def nu_ml(z):
    """Student-t ML for nu on standardised residuals z (unit-variance parametrisation); inf if the optimum is
    at the upper bound (Gaussian limit)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln
    z2 = z ** 2

    def nll(lv):
        nu = 4.0 + np.exp(lv)
        return -np.sum(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
                       - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))
    r = minimize_scalar(nll, bounds=(np.log(0.2), np.log(296.0)), method='bounded', options=dict(xatol=1e-4))
    nu = 4.0 + float(np.exp(r.x))
    return np.inf if nu > 295.0 else nu


def garch_step(e, nu_method='kurt'):
    """The pilot's volatility step on residuals e: GARCH(1,1) by Gaussian QMLE, the residual mean, and nu
    (kurtosis-matched, 'kurt', Student-t ML on the standardised residuals, 'ml', or untruncated kappa, 'kappa')."""
    om, al, be = garch_fit(e); mu = float(e.mean()); ec = e - mu
    hh = garch_filter(ec, om, al, be, ec.var())
    z = ec / np.sqrt(hh)
    nu = (nu_from_kurtosis(z) if nu_method == 'kurt' else nu_of_kappa(kappa_from_kurtosis(z)) if nu_method == 'kappa'
          else nu_ml(z))
    return om, al, be, nu, mu


def differentials_tau(o, e1, Yw, eps_w, h_w, Lam, Gam, tau):
    """d^tau: Stein's identity in the standardised shocks with Stein-kernel weights tau (Section 2)."""
    a, q, Ja, Jq = o['a'], o['q'], o['Ja'], o['Jq']; sig = np.sqrt(h_w)
    Jua = sig[:, None] * (Ja @ Lam) + a[:, None] * Gam
    Juq = sig[:, None] * (Jq @ Lam) + q[:, None] * Gam
    e1S = e1 + np.sum(tau * np.diag(Juq)); gS = a @ Yw - np.sum(tau * np.diag(Jua))
    Ta, Tq = tau[:, None] * Jua, tau[:, None] * Juq
    return e1S ** 2 - (e1S - gS) ** 2 + np.sum(tau * h_w * a * (a + 2 * q)) + np.sum(Ta * Ta.T) + 2 * np.sum(Tq * Ta.T)


def encompassing_tau(o, e1, Yw, eps_w, h_w, Lam, Gam, tau):
    """d^E: the exactly centred encompassing statistic, d^tau without the noise penalty and its credit:
    2 (e1 - V_q) V_a + 2 sum tau h q a + 2 tr(D_tau J^u_q D_tau J^u_a), with V_f = f'E - tr(D_tau J^u_f)."""
    a, q, Ja, Jq = o['a'], o['q'], o['Ja'], o['Jq']; sig = np.sqrt(h_w)
    Jua = sig[:, None] * (Ja @ Lam) + a[:, None] * Gam
    Juq = sig[:, None] * (Jq @ Lam) + q[:, None] * Gam
    e1S = e1 + np.sum(tau * np.diag(Juq)); gS = a @ Yw - np.sum(tau * np.diag(Jua))
    Ta, Tq = tau[:, None] * Jua, tau[:, None] * Juq
    return 2 * e1S * gS + 2 * np.sum(tau * h_w * q * a) + 2 * np.sum(Tq * Ta.T)


def run(enl, zt, m, P=25, resp='pilot', fd=1e-5, target='c5'):
    dates, y, Xr = load_data(enl, target)
    out, S = run_arrays(enl, y, Xr, zt, m, P, resp=resp, fd=fd, dates=dates)
    out['target'] = target
    os.makedirs(OUT, exist_ok=True)
    tag = f'app_{enl}_P{out["P"]}_z{zt if zt == "cv" else format(zt, "g")}_m{m}' + ('' if resp == 'pilot' else '_win') \
        + ('' if target == 'c5' else f'_y{target}')
    json.dump(out, open(f'{OUT}/{tag}.json', 'w'), indent=1)
    np.savez_compressed(f'{OUT}/{tag}.npz', **S)
    print(json.dumps(out), flush=True)
    return out


def nu_score(z2, nu):
    """Score in nu of the unit-variance Student-t log density, at squared standardised residuals z2."""
    from scipy.special import digamma
    q = z2 / (nu - 2.0)
    return (0.5 * (digamma((nu + 1) / 2) - digamma(nu / 2)) - 0.5 / (nu - 2.0) - 0.5 * np.log1p(q)
            + (nu + 1) * z2 / (2 * (nu - 2.0) ** 2 * (1 + q)))


def nu_influence(zz, D, nu, Zg):
    """Influence of the Student-t ML nu with the GARCH QMLE estimated first (Lemma lem:influence):
    -(s_nu + H_ng' zeta_g) / H_nn, with z^2 = e^2/h(theta_g) so d z^2 / d theta_g = -z^2 D."""
    z2 = zz ** 2; s = nu_score(z2, nu); h = 1e-4 * nu
    Hnn = (nu_score(z2, nu + h).mean() - nu_score(z2, nu - h).mean()) / (2 * h)
    ez = 1e-6; ds = (nu_score(z2 + ez, nu) - nu_score(np.maximum(z2 - ez, 0.0), nu)) / (2 * ez)
    Hng = np.mean((ds * (-z2))[:, None] * D, 0)
    return -(s + Zg @ Hng) / Hnn


def run_arrays(enl, y, Xr, zt, m, P=25, resp='pilot', fd=1e-5, dates=None, verbose=True, gseed=0, oracle=None,
               mg=None, jackknife=False, nu_method='kurt', gap=0, har_expand=False, vrec=False):
    """The whole procedure of Section 5 on given series: y (target) and Xr (raw features, None for lags).
    Returns the summary dict and the per-origin series (float32), including the augmented series.
    oracle: None (feasible procedure) or dict(beta=HAR coefficients, sigma2=unconditional variance,
    garch=(omega, alpha, beta), nu=...) to evaluate every statistic at the true parameters (diagnostic);
    a dict with only beta and sigma2 fixes the benchmark at the truth and keeps the pilot GARCH and nu.
    Attribution keys (without 'garch'): garch3=(omega, alpha, beta), nu_true, mu_true replace one component of the
    estimated volatility step and leave the rest, the HAR pilot included, as in the feasible procedure.
    C_true: true response coefficients of the features (nser x 6), replacing the pilot estimates.
    har_expand: the benchmark pilot (HAR coefficients, sigma2, responses) also uses every pre-window date.
    mg: length of the GARCH pilot (default m; the HAR pilot keeps length m), or 'expand' for every pre-window date; jackknife: half-pilot jackknife of the
    volatility step, reported as dPJ, dTJ (2 d(full) - [d(first half) + d(second half)]/2); nu_method 'kurt' or 'ml';
    gap: the GARCH pilot ends gap days before the training window; the variance is filtered through the gap.
    vrec: also the recursive-pilot studentisation of Theorem thm:recursive (needs mg='expand', har_expand=True):
    t = sqrt(n) dbar / V^(1/2), V = V_d + sum_s a_s^2 (G'zeta_s)^2 + 2 n^(-1/2) sum_t sum_(s in W_t) a_s (d_t - dbar) G'zeta_s,
    a_s = n^(-1/2) sum_(t: R_t > s) 1/R_t, keys dP_rec, dT_rec (normal critical values) and out['vrec'].
    Defaults reproduce the version-3 procedure."""
    expand = (mg == 'expand')                                 # GARCH pilot on every pre-window date
    mg = m if (mg is None or expand) else int(mg); gap = int(gap)
    N = len(y)
    if enl == 'lags':
        L0 = max(22, P + 2); ra = np.arange(L0, N)
        H, Hf, X, Xf = lt.design_matrices(y, None, ra, 'har', 'lags', P, first_lag=2)
        nser = 0
    else:
        L0 = 22; ra = np.arange(L0, N)
        H, X = ld.matrices(y, Xr, ra, T); P = X.shape[1]; nser = Xr.shape[1]
    Y = y[ra]; k = H.shape[1]
    i0s = np.arange(max(M_MAX, mg + gap), len(ra) - T)
    if os.environ.get('P2_APP_NMAX'):
        i0s = i0s[:int(os.environ['P2_APP_NMAX'])]
    n = len(i0s)
    nr = 6 * nser if resp == 'pilot' else 0                  # response coefficients in theta
    p = k + 1 + nr
    gsub = set(np.linspace(0, n - 1, min(N_GSUB, n)).astype(int).tolist())
    keys = ['y', 'yhat1', 'yhat2', 'dNC', 'dS', 'dS2', 'dS2hc', 'dP', 'dT', 'dPJ', 'dTJ', 'zt', 'nu', 'dE']
    S = {kk: np.zeros(n) for kk in keys}
    G2 = np.zeros((n, p)); Ghc = np.zeros((n, p)); Z = np.zeros((n, p)); Gmask = np.zeros(n, bool)
    t0 = time.time(); zcur = None; gset = None
    if vrec:
        assert expand and har_expand and oracle is None and not jackknife, 'vrec needs the all-recursive pilot'
        GV, VBASE = [], []
    for j, i0 in enumerate(i0s):
        Hw, Xw, Yw = H[i0:i0 + T], X[i0:i0 + T], Y[i0:i0 + T]
        h, s, rows = H[i0 + T], X[i0 + T], ra[i0:i0 + T]
        be = np.linalg.lstsq(Hw, Yw, rcond=None)[0]; uh = Yw - Hw @ be; s2w = uh @ uh / (T - k)
        e1 = Y[i0 + T] - h @ be
        p0 = 0 if har_expand else i0 - m                       # har_expand: benchmark pilot on every pre-window date
        Hp, Yp = H[p0:i0], Y[p0:i0]
        bp = np.linalg.lstsq(Hp, Yp, rcond=None)[0]; up = Yp - Hp @ bp; s2p = up @ up / (len(Yp) - k)
        if oracle is not None and 'beta' in oracle:
            bp = np.asarray(oracle['beta'], float); up = Yp - Hp @ bp; s2p = float(oracle['sigma2'])
        if zt == 'cv':
            if zcur is None or j % CV_EVERY == 0:
                zcur = cv_penalty(Hp, X[p0:i0], Yp, P)
            ztj = zcur
        else:
            ztj = zt
        z = ztj * P / T
        # feature responses: coefficients from the pilot rows (resp='pilot') or the window rows
        if nser:
            prow = ra[p0:i0] if resp == 'pilot' else rows
            C = []; Zr = []
            tf = ra[i0 + T]
            for c in range(nser):
                A = arx_rows(Xr[:, c], y, prow); cc = np.linalg.lstsq(A, Xr[prow, c], rcond=None)[0]; C.append(cc)
                if resp == 'pilot':
                    zf = arx_rows(Xr[:, c], y, np.array([tf]))[0]
                    Zr.append(np.linalg.solve(A.T @ A / len(prow), zf) * (Xr[tf, c] - zf @ cc))
            C = np.array(C)
            if oracle is not None and 'C_true' in oracle:     # true response coefficients (diagnostic)
                C = np.asarray(oracle['C_true'], float)

        def origin(beta, Cm=None):
            psi = lt.fitted_psi(beta, 'har', T)
            if enl == 'lags':
                return lt.origin(Hw, Xw, s, h, Yw, z, Hf, Xf, psi, standardize=True)
            if resp == 'pilot':
                rl = [resp_from_coef((C if Cm is None else Cm)[c], psi, T) for c in range(nser)]
            else:
                rl = [ld.est_r(Xr[:, c], y, rows, psi, T) for c in range(nser)]
            return lc.origin(Hw, Xw, s, h, Yw, z, lc.HAR_FILT, psi, ld.feature_g(rl, T), standardize=True)

        def stats(o, beta, sig2):
            w = (Yw - Hw @ beta) ** 2
            return lt.differentials(o, e1, Yw, sig2)[2], differentials_hc(o, e1, Yw, w)
        o = origin(bp)
        dNC = lt.differentials(o, e1, Yw, s2w)[0]
        _, dS, dS2 = lt.differentials(o, e1, Yw, s2p)
        dS2hc = differentials_hc(o, e1, Yw, (Yw - Hw @ bp) ** 2)
        # predictable volatility: pilot GARCH(1,1) on the pilot residuals, filtered through the window residuals
        og = oracle is not None and 'garch' in oracle
        if expand and not og:
            ups = Y[:i0] - H[:i0] @ bp
        else:
            ups = up if (og or (mg == m and gap == 0)) else Y[i0 - gap - mg:i0] - H[i0 - gap - mg:i0] @ bp
        upf = ups[:len(ups) - gap] if gap else ups                     # the part the volatility step is fitted on
        if og:
            gset = [(*oracle['garch'], oracle['nu'], 0.0)]
        elif gset is None or j % GARCH_EVERY == 0:
            gset = [garch_step(upf, nu_method)]
            if jackknife:
                hl = len(upf) // 2
                gset += [garch_step(upf[:hl], nu_method), garch_step(upf[hl:], nu_method)]
        dvals = []
        ov = oracle if (oracle is not None and not og) else {}            # attribution: one component at the truth
        if ov:
            gset = [(*(ov['garch3'] if 'garch3' in ov else g[:3]), ov.get('nu_true', g[3]), ov.get('mu_true', g[4]))
                    for g in gset]
        for (om_, al_, be_, nu_g, mu_u) in gset:
            upc = (ups[-2000:] if expand else ups) - mu_u; uw = Yw - Hw @ bp - mu_u   # expand: beta^2000 < 1e-35
            hp = garch_filter(upc, om_, al_, be_, s2p if og else upc.var())
            hw = garch_filter(np.r_[upc[-1:], uw], om_, al_, be_, hp[-1])[1:]
            Lam, Gam = garch_jac(uw, hw, al_, be_)
            tw_ = tau_t(uw / np.sqrt(hw), nu_g)
            dvals.append((differentials_tau(o, e1, Yw, uw, hw, Lam, Gam, np.ones(T)),
                          differentials_tau(o, e1, Yw, uw, hw, Lam, Gam, tw_),
                          encompassing_tau(o, e1, Yw, uw, hw, Lam, Gam, tw_)))
        (dP, dT, dE), nu_ = dvals[0], gset[0][3]
        if len(dvals) == 3:
            dPJ = 2 * dP - 0.5 * (dvals[1][0] + dvals[2][0]); dTJ = 2 * dT - 0.5 * (dvals[1][1] + dvals[2][1])
        else:
            dPJ, dTJ = dP, dT
        if vrec and j in gsub:                                 # gradient of d^P, d^tau in every pilot parameter
            def dpt_at(bv, g, Cm=None):
                om_, al_, be_, nu_g, mu_u = g
                ov_ = origin(bv, Cm)
                upc_ = (Y[:i0] - H[:i0] @ bv)[-2000:] - mu_u; uw_ = Yw - Hw @ bv - mu_u
                hp_ = garch_filter(upc_, om_, al_, be_, upc_.var())
                hw_ = garch_filter(np.r_[upc_[-1:], uw_], om_, al_, be_, hp_[-1])[1:]
                L_, G_ = garch_jac(uw_, hw_, al_, be_)
                tw2_ = tau_t(uw_ / np.sqrt(hw_), nu_g)
                return (differentials_tau(ov_, e1, Yw, uw_, hw_, L_, G_, np.ones(T)),
                        differentials_tau(ov_, e1, Yw, uw_, hw_, L_, G_, tw2_),
                        encompassing_tau(ov_, e1, Yw, uw_, hw_, L_, G_, tw2_))
            g0 = list(gset[0]); Cb = C if nser else None
            base = dpt_at(bp, g0, Cb); gp, gt, ge = [], [], []

            def push(v, h_):
                gp.append((v[0] - base[0]) / h_); gt.append((v[1] - base[1]) / h_); ge.append((v[2] - base[2]) / h_)
            for c in range(k):
                bb = bp.copy(); bb[c] += fd; push(dpt_at(bb, g0, Cb), fd)
            for c, hs in ((0, g0[0] * 1e-4), (1, 1e-5), (2, 1e-5)):
                gg = list(g0); gg[c] += hs; push(dpt_at(bp, gg, Cb), hs)
            if nu_method == 'kappa':                           # gradient in kappa (interior at 0)
                k0 = 0.0 if not np.isfinite(g0[3]) else 1.0 / (g0[3] - 1.0); hs = 1e-4
                gg = list(g0); gg[3] = nu_of_kappa(k0 + hs); push(dpt_at(bp, gg, Cb), hs)
            elif np.isfinite(g0[3]):
                gg = list(g0); hs = 1e-3 * g0[3]; gg[3] += hs; push(dpt_at(bp, gg, Cb), hs)
            else:
                push(base, 1.0)
            for c in range(nser):
                for l in range(6):
                    Cm = C.copy(); Cm[c, l] += fd; push(dpt_at(bp, g0, Cm), fd)
            GV.append((gp, gt, ge)); VBASE.append(base[1] - dT)
        for c in range(1, k):                                  # HAR coefficients (intercept does not enter psi)
            bb = bp.copy(); bb[c] += fd
            a2, ahc = stats(origin(bb), bb, s2p)
            G2[j, c] = (a2 - dS2) / fd; Ghc[j, c] = (ahc - dS2hc) / fd
        bb = bp.copy(); bb[0] += fd                            # intercept enters the hc weights only
        Ghc[j, 0] = (differentials_hc(o, e1, Yw, (Yw - Hw @ bb) ** 2) - dS2hc) / fd
        G2[j, k] = (lt.differentials(o, e1, Yw, s2p + fd)[2] - dS2) / fd
        if nr and j in gsub:                                   # response coefficients, on a subsample
            Gmask[j] = True
            for c in range(nser):
                for l in range(6):
                    Cm = C.copy(); Cm[c, l] += fd
                    a2, ahc = stats(origin(bp, Cm), bp, s2p)
                    G2[j, k + 1 + 6 * c + l] = (a2 - dS2) / fd; Ghc[j, k + 1 + 6 * c + l] = (ahc - dS2hc) / fd
        et = Y[i0 + T] - h @ bp; Qt = Hp.T @ Hp / len(Hp)
        Z[j, :k] = np.linalg.solve(Qt, h) * et; Z[j, k] = et ** 2 - s2p
        if nr:
            Z[j, k + 1:] = np.concatenate(Zr)
        a = o['a']
        for kk, v in dict(y=Y[i0 + T], yhat1=h @ be, yhat2=h @ be + a @ Yw, dNC=dNC, dS=dS, dS2=dS2,
                          dS2hc=dS2hc, dP=dP, dT=dT, dPJ=dPJ, dTJ=dTJ, zt=ztj, nu=nu_ if np.isfinite(nu_) else 0.0, dE=dE).items():
            S[kk][j] = v
        if verbose and (j + 1) % 500 == 0:
            print(f'{enl} P={P} z~={zt} m={m}: {j + 1}/{n} {time.time() - t0:.0f}s', flush=True)

    # sensitivities: HAR and sigma^2 parts averaged over all origins, response part over the subsample
    def gbar(Gm):
        g = Gm[:, :k + 1].mean(0)
        return np.concatenate([g, Gm[Gmask, k + 1:].mean(0)]) if nr else g
    aug2 = S['dS2'] + Z @ gbar(G2); aughc = S['dS2hc'] + Z @ gbar(Ghc)
    b4 = int(n ** 0.25); nw = int(math.floor(4 * (n / 100) ** (2 / 9))); bfx = 2 * T
    cw = (S['y'] - S['yhat1']) ** 2 - (S['y'] - S['yhat2']) ** 2 + (S['yhat1'] - S['yhat2']) ** 2
    mse1 = float(np.mean((S['y'] - S['yhat1']) ** 2)); mse2 = float(np.mean((S['y'] - S['yhat2']) ** 2))
    first = str(dates[ra[i0s[0] + T]].date()) if dates is not None else int(ra[i0s[0] + T])
    last = str(dates[ra[i0s[-1] + T]].date()) if dates is not None else int(ra[i0s[-1] + T])
    tt = {}
    for name, d, ag in (('dS2', S['dS2'], aug2), ('dS2hc', S['dS2hc'], aughc)):
        tt[f'{name}_b4'] = tstat(d, ag, b4); tt[f'{name}_b25'] = tstat(d, ag, 25)
        tt[f'{name}_rectT'] = tstat(d, ag, T, 'rectangular'); tt[f'{name}_fb'] = tstat(d, ag, bfx)
    tt['dS_b4'] = tstat(S['dS'], S['dS'], b4)
    Mfb = max(m, mg + gap) + T                                       # primary rule: fixed-b Bartlett, M = pilot range + T, plain d
    for name in ('dNC', 'dS2', 'dS2hc', 'dP', 'dT', 'dPJ', 'dTJ', 'dE'):
        tt[f'{name}_fbm'] = tstat(S[name], S[name], Mfb)
    tt['dNC_nw'] = nw_t(S['dNC'], nw); tt['dNC_fb'] = tstat(S['dNC'], S['dNC'], bfx)
    tt['CW_nw'] = nw_t(cw, nw); tt['CW_fb'] = tstat(cw, cw, bfx)
    vrec_out = None; wsave = {}
    if vrec:                                                   # Theorem thm:recursive: pilot influences at the last origin
        om_, al_, be_, nu_g, mu_u = gset[0]; i0L = int(i0s[-1])
        Gp = np.mean([np.array(g[0]) for g in GV], 0); Gt = np.mean([np.array(g[1]) for g in GV], 0); Ge = np.mean([np.array(g[2]) for g in GV], 0)
        HL, YL = H[:i0L], Y[:i0L]; eL = YL - HL @ bp
        Zb = (np.linalg.solve(HL.T @ HL / i0L, HL.T) * eL).T
        ec = eL - mu_u; e2 = ec ** 2; hh = np.empty(i0L); dh = np.zeros((i0L, 3)); hh[0] = ec.var()
        for t_ in range(1, i0L):
            hh[t_] = om_ + al_ * e2[t_ - 1] + be_ * hh[t_ - 1]
            dh[t_] = np.array([1.0, e2[t_ - 1], hh[t_ - 1]]) + be_ * dh[t_ - 1]
        D = dh / hh[:, None]; zz = ec / np.sqrt(hh)
        Zg = (np.linalg.solve(D.T @ D / i0L, D.T) * (zz ** 2 - 1)).T
        if nu_method == 'kappa':
            Zn = kappa_influence(zz, D, Zg)[:, None]
        else:
            Zn = nu_influence(zz, D, nu_g, Zg)[:, None] if np.isfinite(nu_g) else np.zeros((i0L, 1))
        Zc = []
        for c in range(nser):
            prow = ra[:i0L]; A = arx_rows(Xr[:, c], y, prow); res = Xr[prow, c] - A @ C[c]
            Zc.append((np.linalg.solve(A.T @ A / i0L, A.T) * res).T)
        ZZ = np.hstack([Zb, Zg, Zn] + Zc)
        csum = np.cumsum((1.0 / i0s)[::-1])[::-1]
        idx = np.searchsorted(i0s, np.arange(i0L), side='right')
        aw = np.where(idx < n, csum[np.minimum(idx, n - 1)], 0.0) / np.sqrt(n)
        pi_hat = n / float(i0s[0])
        vrec_out = dict(pi_hat=pi_hat, lam=2 * (1 - np.log1p(pi_hat) / pi_hat), sum_a2=float(np.sum(aw ** 2)),
                        n_grad=len(GV), base_err=float(np.max(np.abs(VBASE))),
                        zeta_mean=[float(v) for v in ZZ.mean(0)[:k + 4]], G_dT=[float(v) for v in Gt], G_dE=[float(v) for v in Ge])
        for name, xi in (('dP', ZZ @ Gp), ('dT', ZZ @ Gt), ('dE', ZZ @ Ge)):
            dser = S[name]; ax = aw * xi
            cs = np.r_[0.0, np.cumsum(np.r_[ax, np.zeros(len(Y) - i0L)])]
            win = cs[i0s + T + 1] - cs[i0s]
            cross = float(np.sum((dser - dser.mean()) * win) / np.sqrt(n))
            vd = lrv(dser, T, 'rectangular'); vpil = float(np.sum(ax ** 2)); V = vd + vpil + 2 * cross
            tt[f'{name}_rec'] = float(np.sqrt(n) * dser.mean() / np.sqrt(V)) if V > 0 else float('nan')
            tt[f'{name}_rectd'] = float(np.sqrt(n) * dser.mean() / np.sqrt(vd)) if vd > 0 else float('nan')
            # PSD form: calendar-time series with d_t - dbar at forecast dates and sqrt(n) a_s xi_s at pilot dates
            # d_t(theta_t) carries the pilot term G'(theta_t - theta); remove its first-order part before the
            # calendar-time sum, which adds it back once through a_s xi_s
            cxi = np.r_[0.0, np.cumsum(xi)]; pil = cxi[i0s] / i0s
            dtl = dser - pil; dtl = dtl - dtl.mean()
            vdt = lrv(dtl, T, 'rectangular')
            wcal = np.zeros(len(Y)); wcal[:i0L] += np.sqrt(n) * ax; np.add.at(wcal, i0s + T, dtl)
            wsave[name] = wcal.copy()                        # calendar-time series, for the block bootstrap-t
            VB = {bm: lrv_sum(wcal, bm * T) / n for bm in (1, 2, 4)}
            for bm, vb in VB.items():
                tt[f'{name}_recB{bm}'] = float(np.sqrt(n) * dser.mean() / np.sqrt(vb))
            vrec_out[name] = dict(Vd=float(vd), Vd_tilde=float(vdt), Vpilot=vpil, cross=cross, V=float(V),
                                  VB1=VB[1], VB2=VB[2], VB4=VB[4], sd_pilot_component=float(np.std(pil)))
    out = dict(version=3, enl=enl, P=int(P), ztilde=zt, resp=resp, m=m, T=T, n=n, first_forecast=first,
               last_forecast=last, mse_bench=mse1, mse_enl=mse2, gap=(mse1 - mse2) / mse1,
               mean={kk: float(S[kk].mean()) for kk in ('dNC', 'dS', 'dS2', 'dS2hc', 'dP', 'dT', 'dPJ', 'dTJ', 'zt', 'nu', 'dE')},
               fixedb_m=dict(M=Mfb, b_over_n=Mfb / n, two=fixedb_cv(Mfb / n, 'two')),
               pilot=dict(mg='expand' if expand else mg, jackknife=bool(jackknife), nu_method=nu_method, gap=gap, har_expand=bool(har_expand)),
               t=tt, vrec=vrec_out, bandwidths=dict(b4=b4, nw=nw, fixedb=bfx),
               fixedb_cv=dict(b_over_n=bfx / n, two=fixedb_cv(bfx / n, 'two'), one=fixedb_cv(bfx / n, 'one')),
               seconds=time.time() - t0)
    S32 = {kk: v.astype(np.float32) for kk, v in S.items()}
    S32.update(aug2=aug2.astype(np.float32), aughc=aughc.astype(np.float32), cw=cw.astype(np.float32))
    for nm_, w_ in wsave.items():                              # vrec only: series w_i of eq:VB (length = all dates)
        S32[f'wcal_{nm_}'] = w_.astype(np.float32)
    return out, S32


if __name__ == '__main__':
    enl, zt, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
    zt = 'cv' if zt == 'cv' else float(zt)
    run(enl, zt, m, P=int(sys.argv[4]) if len(sys.argv) > 4 else 25,
        resp=sys.argv[5] if len(sys.argv) > 5 else 'pilot', target=sys.argv[6] if len(sys.argv) > 6 else 'c5')
