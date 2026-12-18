"""Note LT v2 core: weights, Jacobians wrt window innovations, Stein-corrected differentials.
Features enter through response arrays g_p (innovation-response representation, Section 7 of the note)."""
import numpy as np, math, json, zlib, time

def psi_ar(coef, T):
    p=len(coef); psi=np.zeros(T+1); psi[0]=1.0
    for k in range(1,T+1):
        psi[k]=sum(coef[j]*psi[k-1-j] for j in range(p) if k-1-j>=0)
    return psi

def har_coefs(b=(0.35,0.35,0.25)):
    c=np.zeros(22); c[0]+=b[0]; c[:5]+=b[1]/5; c[:22]+=b[2]/22; return c

def conv_filter(f, psi, T):
    """f: dict lag->coef, lags >= 0. g[k] = sum_l f_l psi_{k-l}."""
    g=np.zeros(T+1)
    for l,c in f.items():
        if l<=T: g[l:]+=c*psi[:T+1-l]
    return g

def toe(g,T):
    idx=np.arange(T); d=idx[:,None]-idx[None,:]
    return np.where(d>=0, g[np.clip(d,0,T)], 0.0)

def arx_response(phi_x, pi, psi, T):
    """r[k] = d x_t / d eps_{t-k} for x_t = phi_x x_{t-1} + sum_l pi_l y_{t-l} + xi_t (pi: dict lag>=0 -> coef)."""
    g0=conv_filter(pi,psi,T); r=np.zeros(T+1)
    for k in range(T+1):
        r[k]=g0[k]+(phi_x*r[k-1] if k>=1 else 0.0)
    return r

def row_response(r, lag, T):
    """Feature used at row t is x_{t-lag}: g[k] = r[k-lag] for k>=lag (lag>=1 keeps it strictly causal)."""
    g=np.zeros(T+1); g[lag:]=r[:T+1-lag]; return g

HAR_FILT=[None,{1:1.0},{l:1/5 for l in range(1,6)},{l:1/22 for l in range(1,23)}]
AR3_FILT=[None,{1:1.0},{2:1.0},{3:1.0}]

def origin(H, X, s, h, Yw, z, Hfilt, psi, Xg, standardize=False, needJ=True):
    """Weights a, q and Jacobians J_a, J_q wrt window innovations (Lemmas jac, std; Corollary resp).
    Xg: per feature None (F0-measurable) or response array g_p (len T+1, g_p[0]=0)."""
    T,P=X.shape
    HtH_inv=np.linalg.inv(H.T@H); K=H@HtH_inv; beta=HtH_inv@(H.T@Yw)
    mu=X.mean(0) if standardize else np.zeros(P); Xc=X-mu
    sd2=(Xc**2).mean(0) if standardize else np.ones(P)
    MX=X-K@(H.T@X); Gi=np.linalg.inv(MX.T@MX/T+z*np.diag(sd2))
    w=Gi@(s-mu); b=X@w/T; a=MX@w/T; gam=K.T@b; q=K@h; bh=HtH_inv@h
    out=dict(a=a,q=q,beta=beta,uh=Yw-H@beta)
    if not needJ: return out
    M=np.eye(T)-K@H.T; MXG=MX@Gi; R=np.eye(T)-MXG@X.T/T
    sidx=np.arange(T)
    fr=lambda g: np.where(T-sidx>=0, g[np.clip(T-sidx,0,T)], 0.0)
    dMb=np.zeros((T,T)); Jq=np.zeros((T,T))
    for c,f in enumerate(Hfilt):
        if f is None: continue
        g=conv_filter(f,psi,T); Dc=toe(g,T); dh=fr(g)
        dMb-= gam[c]*(M@Dc)+np.outer(K[:,c],a@Dc)
        Jq += bh[c]*(M@Dc)-np.outer(K[:,c],q@Dc)+np.outer(K[:,c],dh)
    Ja=R@dMb
    act=[p for p in range(P) if Xg[p] is not None]
    if act:
        gw=np.zeros(T+1); Ad=np.zeros((P,T)); Sd=np.zeros((P,T)); Mu=np.zeros((P,T)); V2=np.zeros((P,T))
        for p in act:
            g=Xg[p]; gw+=w[p]*g; Dp=toe(g,T)
            Ad[p]=a@Dp; Sd[p]=fr(g)
            if standardize:
                Mu[p]=Dp.sum(0)/T; V2[p]=2*(Xc[:,p]@Dp)/T
        Ja+= R@M@toe(gw,T)/T - MXG@Ad/T + MXG@(Sd-Mu)/T - MXG@(z*w[:,None]*V2)/T
    out.update(Ja=Ja,Jq=Jq,Da=np.trace(Ja),Dq=np.trace(Jq))
    return out

def differentials(o, e1, Yw, sig2):
    a=o['a']; Psi=a@a; gh=a@Yw
    dCC=e1**2-(e1-gh)**2+sig2*Psi
    e1S=e1+sig2*o['Dq']; gS=gh-sig2*o['Da']
    dS=e1S**2-(e1S-gS)**2+sig2*Psi
    dS2=dS+sig2**2*(np.sum(o['Ja']*o['Ja'].T)+2*np.sum(o['Jq']*o['Ja'].T))
    return dCC,dS,dS2

def nw_t(d):
    n=len(d); m=d.mean(); e=d-m; L=int(math.floor(4*(n/100)**(2/9)))
    v=e@e/n
    for l in range(1,L+1): v+=2*(1-l/(L+1))*(e[l:]@e[:-l])/n
    return math.sqrt(n)*m/math.sqrt(v)
