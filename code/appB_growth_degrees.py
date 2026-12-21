"""Supplement S2, Table S.1 (growth degrees): single-origin d^tau under GARCH(1,1)-t.
Design: target y_t = 0.3 + 0.35 y_{t-1} + 0.40 mean(y_{t-1..t-5}) + eps_t; benchmark H = (1, y_{t-1}, mean5);
features = lags 1..6 (or (lag1+lag2)/2, lags 2..6 with MIXED=1), window-standardised ridge z=1; T=40;
GARCH (omega, alpha, beta) = (0.05, 0.05, 0.90); standardised Student-t shocks.
d^tau built in u-coordinates with JAX (J^u = Jacobian of sigma*weights in u).
Outputs:
 (a) centring: mean d^tau ~ 0 at nu = 6, 9.4, 14 (2e5 draws each);
 (b) Hill tail index of |d^tau| vs min(nu/4, kappa/2);
 (c) growth degree in one large shock u_s = x (x = 1e2..1e4, median |d| slope): 2 for early dates, 4 for the
     last dates whose shocks enter the forecast row outside the benchmark span, 3 at date T with pure own lags
     (lag-1 feature residualised away, adot = 0), 4 at date T with the mixed feature.
"""
import os
os.environ["JAX_ENABLE_X64"] = "1"
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
T, NL, z = 40, 6, 1.0
c0, ph1, ph5 = 0.3, 0.35, 0.40
om, al, be = 0.05, 0.05, 0.90
MIXED = os.environ.get("MIXED", "0") == "1"

def mean_fn(yl): return c0 + ph1*yl[0] + ph5*jnp.mean(yl[:5])

def path(u, pre, s1):
    def step(c, ut):
        yb, h = c; sig = jnp.sqrt(h); e = sig*ut; y = mean_fn(yb[::-1]) + e
        return (jnp.concatenate([yb[1:], y[None]]), om + al*e**2 + be*h), (y, sig, e)
    (_, hT1), (ys, sig, eps) = jax.lax.scan(step, (pre, s1), u)
    return ys, sig, eps, hT1

def weights(ys, pre):
    full = jnp.concatenate([pre, ys]); P0 = pre.shape[0]
    LX = jax.vmap(lambda t: jax.lax.dynamic_slice(full, (t-NL,), (NL,))[::-1])(jnp.arange(P0, P0+T))
    H = jnp.stack([jnp.ones(T), LX[:, 0], LX[:, :5].mean(1)], 1)
    lf = jax.lax.dynamic_slice(full, (P0+T-NL,), (NL,))[::-1]
    h = jnp.array([1.0, lf[0], lf[:5].mean()])
    if MIXED:
        X = jnp.concatenate([LX[:, :2].mean(1, keepdims=True), LX[:, 1:]], 1); s = jnp.concatenate([lf[:2].mean(keepdims=True), lf[1:]])
    else:
        X, s = LX, lf
    K = H@jnp.linalg.inv(H.T@H); q = K@h; M = jnp.eye(T) - K@H.T
    G = X.T@M@X/T + z*jnp.diag(X.var(0))
    return q, M@X@jnp.linalg.solve(G, s - X.mean(0))/T

def dtau(u_all, pre, s1, nu):
    u, uT1 = u_all[:T], u_all[T]; c2 = nu/(nu-2.0)
    def phis(v):
        ys, sig, eps, hT1 = path(v, pre, s1); q, a = weights(ys, pre)
        return jnp.concatenate([sig*q, sig*a]), (sig, eps, hT1, q, a)
    _, (sig, eps, hT1, q, a) = phis(u)
    Ju = jax.jacfwd(lambda v: phis(v)[0])(u); Jq, Ja = Ju[:T], Ju[T:]
    tau = (c2*u**2 + nu)/((nu-1)*c2)
    Va = eps@a - jnp.sum(tau*jnp.diag(Ja)); Vq = eps@q - jnp.sum(tau*jnp.diag(Jq))
    DJa, DJq = tau[:, None]*Ja, tau[:, None]*Jq
    return (2*jnp.sqrt(hT1)*uT1*Va - 2*Vq*Va - Va**2 + jnp.sum(tau*sig**2*a*(a+2*q))
            + jnp.trace(DJa@DJa) + 2*jnp.trace(DJq@DJa))

dt_batch = jax.jit(jax.vmap(dtau, in_axes=(0, 0, 0, None)))

def tsh(rng, nu, size): return rng.standard_t(nu, size=size)*np.sqrt((nu-2)/nu)

def draw(rng, n, nu, burn=300):
    U = tsh(rng, nu, (n, burn)); y = np.full((n, NL), c0/(1-ph1-ph5)); h = np.full(n, om/(1-al-be))
    for t in range(burn):
        e = np.sqrt(h)*U[:, t]; yn = c0 + ph1*y[:, -1] + ph5*y[:, -5:].mean(1) + e
        h = om + al*e**2 + be*h; y = np.concatenate([y[:, 1:], yn[:, None]], 1)
    return y, h, tsh(rng, nu, (n, T+1))

def hill(x, k):
    xs = np.sort(np.abs(x))[::-1]; return 1/np.mean(np.log(xs[:k]/xs[k]))

def degree_test(nu, dates, xs=(1e1, 1e2, 1e3, 1e4), n=2000, seed=11):
    pre, s1, ua = draw(np.random.default_rng(seed), n, nu); out = {}
    for s in dates:
        med = []
        for x in xs:
            u2 = ua.copy(); u2[:, s] = x
            med.append(np.median(np.abs(np.asarray(dt_batch(jnp.array(u2), jnp.array(pre), jnp.array(s1), nu)))))
        out[s] = float(np.polyfit(np.log(xs[1:]), np.log(med[1:]), 1)[0])
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for nu in (6.0, 9.4, 14.0):
        ds = []
        for _ in range(100):
            pre, s1, ua = draw(rng, 2000, nu)
            ds.append(np.asarray(dt_batch(jnp.array(ua), jnp.array(pre), jnp.array(s1), nu)))
        d = np.concatenate(ds)
        print(nu, d.mean(), d.std()/np.sqrt(d.size), {k: hill(d, k) for k in (200, 500, 1000, 2000)})
    print(degree_test(9.4, [0, 10, 20, 30, T-6, T-5, T-4, T-3, T-2, T-1]))
