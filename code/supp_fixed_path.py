"""Supplement S2: checks of Proposition S.2.
Toy: intercept-only benchmark, ridge (penalty z) on the target's first lag, y_t = mu + eps_t, GARCH(1,1).
(1) sympy: coefficients of eps_j^2 eps_T^2 in P = 2 e1 a1'E  ->  4/T^3 (j<T), extra -2/T^2 at j=T-1.
(2) Monte Carlo (common random numbers, 4e6 draws per cell): exact d^S2 at z = 320 against
    E d^S2 = -(2/(z T^2)) [gamma_1 - (2/T) sum_{k<T} gamma_k] + O(z^-2).
(3) Monte Carlo (common random numbers, 1e7 draws per cell): the leading term E P / alpha against the formula.
The paper reports the results after the proof of Proposition S.2.  Usage: python code/supp_fixed_path.py
"""
import numpy as np, sympy as sp

def sym_check(T):
    e = sp.symbols('e0:%d' % (T+2)); mu = sp.Symbol('mu'); b = sp.Symbol('b')
    y = [mu+ei for ei in e]; x = [y[t-1] for t in range(1,T+1)]; E = [e[t] for t in range(1,T+1)]
    a1E = y[T]*sum((x[i]-sum(x)/T)*E[i] for i in range(T))/T
    P = sp.expand(2*(e[T+1]-sum(E)/T)*a1E)
    tot = sum(b**(k-1)*sp.diff(P, e[t-k], 2, e[t], 2) for t in range(T+2) for k in range(1,t+1))
    formula = 4*(sp.Rational(4,T**3)*sum(b**(T-1-j) for j in range(1,T)) - sp.Rational(2,T**2))
    return sp.simplify(tot-formula)

def weights(eps0,E,s,mu,z):
    N,T=E.shape; X=mu+np.concatenate([eps0[:,None],E[:,:-1]],1); Xc=X-X.mean(1,keepdims=True)
    return Xc*(s/(T*((Xc**2).sum(1)/T+z)))[:,None]

def dSS(eps0,E,eT1,mu,z,sb2=1.0,h=1e-5):
    N,T=E.shape; a=weights(eps0,E,mu+E[:,-1],mu,z); J=np.empty((N,T,T))
    for r in range(T):
        Ep=E.copy();Ep[:,r]+=h;Em=E.copy();Em[:,r]-=h
        J[:,:,r]=(weights(eps0,Ep,mu+Ep[:,-1],mu,z)-weights(eps0,Em,mu+Em[:,-1],mu,z))/(2*h)
    e1=eT1-E.mean(1); nu=(a*E).sum(1)-sb2*np.trace(J,axis1=1,axis2=2)
    return e1**2-(e1-nu)**2+sb2*(a**2).sum(1)+sb2**2*np.einsum('nij,nji->n',J,J)

def garch_paths(alpha,beta,U):
    h=np.ones(U.shape[0]); eps=np.empty_like(U)
    for t in range(U.shape[1]):
        eps[:,t]=np.sqrt(h)*U[:,t]; h=(1-alpha-beta)+alpha*eps[:,t]**2+beta*h
    return eps

def formula(alpha,beta,T,z):
    s=alpha+beta; E4=3*(1-s*s)/(1-s*s-2*alpha**2); rho=alpha*(1-alpha*beta-beta**2)/(1-2*alpha*beta-beta**2)
    g1=(E4-1)*rho; S=g1*sum(s**k for k in range(T-1))
    return -(2/(z*T**2))*(g1-(2/T)*S)

if __name__=='__main__':
    print([sym_check(T) for T in (3,4,5,7)])
    rng=np.random.default_rng(7); T,mu,z,burn=5,0.3,320.0,60
    for beta in (0.0,0.5):
        dd=[]
        for _ in range(40):
            U=rng.standard_normal((100000,burn+T+2)); w0=garch_paths(0.0,beta,U)[:,burn:]; w1=garch_paths(0.1,beta,U)[:,burn:]
            dd.append(dSS(w1[:,0],w1[:,1:T+1],w1[:,T+1],mu,z)-dSS(w0[:,0],w0[:,1:T+1],w0[:,T+1],mu,z))
        dd=np.concatenate(dd); print(beta, z*dd.mean(), z*dd.std()/np.sqrt(dd.size), z*formula(0.1,beta,T,z))

    def P(eps0, E, eT1, mu=0.3):
        N, T = E.shape; X = mu + np.concatenate([eps0[:, None], E[:, :-1]], 1); Xc = X - X.mean(1, keepdims=True); s = mu + E[:, -1]
        a1 = Xc * s[:, None] / T
        trJ = (-s * (T - 1) / T + E[:, -2] - np.concatenate([eps0[:, None], E[:, :-1]], 1).mean(1)) / T
        return 2 * (eT1 - E.mean(1)) * ((a1 * E).sum(1) - trJ)
    for al, be in [(0.1, 0.5), (0.03, 0.5), (0.1, 0.8), (0.03, 0.8)]:
        rng = np.random.default_rng(11); acc = []
        for _ in range(50):
            U = rng.standard_normal((200000, burn + T + 2)); w1 = garch_paths(al, be, U)[:, burn:]; w0 = garch_paths(0.0, be, U)[:, burn:]
            acc.append((P(w1[:, 0], w1[:, 1:T + 1], w1[:, T + 1]) - P(w0[:, 0], w0[:, 1:T + 1], w0[:, T + 1])) / al)
        d = np.concatenate(acc); print(al, be, d.mean(), d.std() / np.sqrt(d.size), z * formula(al, be, T, z) / al)
