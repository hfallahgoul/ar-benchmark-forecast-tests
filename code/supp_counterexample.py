"""Checks for Proposition S.5 (the counterexample) of the supplement and Table S.2.

1. Symbolic: the general-T moments E[FG], E[G^2] and the corrected interaction I_lambda reproduce
   the two exact T = 10, z = 2 expressions of the proposition; E[G^2] is rebuilt from the
   conditional Gaussian moments of the appendix.
2. Monte Carlo at one origin: F, G and the interaction simulated directly (4e7 draws).
Needs sympy.  Usage (from the repository root): python code/supp_counterexample.py [ndraw]
"""
import sys
import numpy as np
import sympy as sp

# ---------------------------------------------------------------- 1. symbolic
h, Tn, al = sp.symbols('varrho T alpha', positive=True)
tau = 1 + 2 * h; b = (2 + 3 * h) / tau
N = 4 * (Tn - 1) * (Tn + 6) * h**3 + (4 * Tn**2 + 22 * Tn + 12) * h**2 + (Tn + 4) * (Tn + 5) * h + 2 * (Tn + 1)
EFG = al * h**2 * (Tn + 4) / (Tn * tau)
EG2 = al**2 * h * N / (Tn * (Tn - 3) * tau**3)
I = h / (Tn * tau) * (-al + al**2 * (2 + Tn * h) / (tau * (Tn - 3)))
# E[G^2] from the conditional moments
Em2 = (h / tau)**2 * tau * (1 - 1 / Tn) + (1 + h / tau)**2 * tau / Tn
Ec2m2 = al**2 * ((h / tau)**2 / Tn + (1 + h / tau)**2 / (Tn * (Tn - 3)))
Ec2 = al**2 / (tau * (Tn - 3)); Ec11 = al**2 / (Tn * tau * (Tn - 3)); Ec1m = -(h / tau) * al / Tn
EL2v2 = (h * al**2 / tau**2) * (Em2 + 1 + h * b) + b * (Ec2m2 + (1 + h * b) * Ec2) + 2 * h * b**2 * Ec11 \
    + 4 * (-al / tau) * b * h * Ec1m
print('E[G^2] from conditional moments minus formula:', sp.simplify(h * EL2v2 - EG2))
sub = {Tn: 10, al: sp.Rational(1, 3)}
mu = (2 * EFG - EG2).subs(sub); ed = (2 * EFG - EG2 - 2 * I).subs(sub)
print('mu_S residual   :', sp.simplify(mu - h * (888 * h**3 + 860 * h**2 + 189 * h - 11) / (315 * (1 + 2 * h)**3)))
print('E dS2 residual  :', sp.simplify(ed - h * (888 * h**3 + 924 * h**2 + 259 * h + 8) / (315 * (1 + 2 * h)**3)))
root = sp.nsolve(888 * h**3 + 860 * h**2 + 189 * h - 11, h, 0.05)
print('sign change at varrho =', root, ' lambda =', sp.sqrt(root))


# ---------------------------------------------------------------- 2. Monte Carlo at one origin
def mc(rho2, T=10, z=2.0, R=4_000_000, seed=1, chunk=200_000):
    g = np.random.default_rng(seed); lam = np.sqrt(rho2); a_ = 1 / (1 + z)
    acc = np.zeros(3); acc2 = np.zeros(3)
    for _ in range(R // chunk):
        U = g.standard_normal((chunk, 3 * T + 1)); E = g.standard_normal((chunk, 2 * T + 1))
        dates = np.arange(1 - T, T + 2)
        s = U[:, dates - 1 + 2 * T] - U[:, dates - T - 1 + 2 * T]
        yy = lam * s + E
        X = yy[:, :T]; Y = yy[:, T:2 * T]; u = s[:, T:2 * T]; f = s[:, 2 * T]
        Xb = X.mean(1, keepdims=True); PX = X - Xb; S = (PX**2).sum(1, keepdims=True)
        c = a_ * PX / S; vp = Y[:, 0] - Xb[:, 0]; L = (u * c).sum(1)
        F = lam * (f - u.mean(1)); Gv = lam * L * vp; Iv = lam * L / T + lam * L * c[:, 0] * vp
        v = np.stack([F * Gv, Gv**2, Iv], 1); acc += v.sum(0); acc2 += (v**2).sum(0)
    mean = acc / R; se = np.sqrt(acc2 / R - mean**2) / np.sqrt(R)
    return mean, se


R = int(float(sys.argv[1])) if len(sys.argv) > 1 else 40_000_000
for r2 in (1.0, 0.25):
    m, se = mc(r2, R=R)
    f = [float(e.subs(sub).subs(h, r2)) for e in (EFG, EG2, I)]
    print(f'varrho={r2}: MC [E FG, E G^2, I] = {np.round(m, 6)}  se {np.round(se, 6)}  formula {np.round(f, 6)}')
