"""Supplement S2, Table S.1: growth degree of d^E (and d^tau, for comparison) in one large shock, as in
p2_moment_growth_check.py (same design, same JAX construction; MIXED=1 for the mixed lag feature).
d^E = 2 (sqrt(h_{T+1}) u_{T+1} - V_q) V_a + 2 sum tau sigma^2 q a + 2 tr(D_tau J^u_q D_tau J^u_a).
Also: centring of d^E at nu = 9.4.  Usage: [MIXED=1] python p2_moment_growth_dE.py"""
import os, json, numpy as np
os.environ["JAX_ENABLE_X64"] = "1"
from importlib.machinery import SourceFileLoader
g = SourceFileLoader('mg', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'appB_growth_degrees.py')).load_module()
import jax, jax.numpy as jnp
T = g.T
def dE(u_all, pre, s1, nu):
    u, uT1 = u_all[:T], u_all[T]; c2 = nu/(nu-2.0)
    def phis(v):
        ys, sig, eps, hT1 = g.path(v, pre, s1); q, a = g.weights(ys, pre)
        return jnp.concatenate([sig*q, sig*a]), (sig, eps, hT1, q, a)
    _, (sig, eps, hT1, q, a) = phis(u)
    Ju = jax.jacfwd(lambda v: phis(v)[0])(u); Jq, Ja = Ju[:T], Ju[T:]
    tau = (c2*u**2 + nu)/((nu-1)*c2)
    Va = eps@a - jnp.sum(tau*jnp.diag(Ja)); Vq = eps@q - jnp.sum(tau*jnp.diag(Jq))
    DJa, DJq = tau[:, None]*Ja, tau[:, None]*Jq
    return 2*(jnp.sqrt(hT1)*uT1 - Vq)*Va + 2*jnp.sum(tau*sig**2*q*a) + 2*jnp.trace(DJq@DJa)
dE_b = jax.jit(jax.vmap(dE, in_axes=(0, 0, 0, None)))
def deg(fun, nu, dates, xs=(1e1, 1e2, 1e3, 1e4), n=1000, seed=11):
    pre, s1, ua = g.draw(np.random.default_rng(seed), n, nu); out = {}
    for s in dates:
        med = []
        for x in xs:
            u2 = ua.copy(); u2[:, s] = x
            med.append(np.median(np.abs(np.asarray(fun(jnp.array(u2), jnp.array(pre), jnp.array(s1), nu)))))
        out[int(s)] = round(float(np.polyfit(np.log(xs[1:]), np.log(med[1:]), 1)[0]), 2)
    return out
if __name__ == "__main__":
    dates = [0, 10, 20, 30, T-6, T-5, T-4, T-3, T-2, T-1, T]
    rng = np.random.default_rng(5); ds = []
    for _ in range(20):
        pre, s1, ua = g.draw(rng, 2000, 9.4); ds.append(np.asarray(dE_b(jnp.array(ua), jnp.array(pre), jnp.array(s1), 9.4)))
    d = np.concatenate(ds)
    res = dict(mixed=g.MIXED, mean_dE=float(d.mean()), se=float(d.std()/np.sqrt(d.size)),
               deg_dE=deg(dE_b, 9.4, dates), deg_dtau=deg(g.dt_batch, 9.4, dates))
    print(json.dumps(res), flush=True)
