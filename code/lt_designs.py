"""Sharp-null designs for Note LT v2 (HAR target and benchmark) and real-time ARX estimation of feature responses."""
import numpy as np, math
from lt_core import *

TC=har_coefs()

def gen(g, m, design, nser=5, garch=False, t5=False):
    """Returns y, raw feature series (m x nser), eps, true responses (per series)."""
    if t5: eps=g.standard_t(5,m)/math.sqrt(5/3)
    else: eps=g.standard_normal(m)
    if garch:   # GARCH(1,1) scale, unit unconditional variance
        om,al,be=0.05,0.10,0.85; h=np.ones(m); z0=eps.copy()
        for t in range(1,m):
            h[t]=om+al*(z0[t-1]**2*h[t-1])+be*h[t-1]
        eps=z0*np.sqrt(h)
    y=np.zeros(m)
    for t in range(22,m): y[t]=TC@y[t-22:t][::-1]+eps[t]
    Xr=np.zeros((m,nser)); resp=[]
    if design=="exog":
        for k in range(nser):
            for t in range(1,m): Xr[t,k]=0.95*Xr[t-1,k]+math.sqrt(1-0.95**2)*g.standard_normal()
            resp.append(None)
    elif design=="stambaugh":
        lams=np.linspace(-0.6,0.6,nser)
        for k in range(nser):
            nu=g.standard_normal(m)
            for t in range(1,m): Xr[t,k]=0.95*Xr[t-1,k]+lams[k]*eps[t]+math.sqrt(1-lams[k]**2)*nu[t]
            resp.append(('stamb',0.95,lams[k]))
    elif design=="feedback":
        gams=np.linspace(0.1,0.5,nser)
        for k in range(nser):
            nu=g.standard_normal(m)
            for t in range(1,m): Xr[t,k]=0.9*Xr[t-1,k]+gams[k]*y[t-1]+nu[t]
            resp.append(('arx',0.9,{1:gams[k]}))
    elif design=="measures":   # other estimates of the same day's (log) variance
        sds=np.linspace(0.2,0.6,nser)
        for k in range(nser):
            eta=np.zeros(m); u=g.standard_normal(m)
            for t in range(1,m): eta[t]=0.3*eta[t-1]+sds[k]*u[t]
            if k==nser-1:   # jump-contaminated measure on the level scale
                J=g.exponential(0.3,m)*(g.random(m)<0.1)
                Xr[:,k]=np.log(np.exp(y)+J)+eta
                resp.append(('nonlin',))
            else:
                Xr[:,k]=y+0.1*k+eta
                resp.append(('arx',0.0,{0:1.0}))
    return y,Xr,eps,resp

def true_r(rsp, psi, T):
    if rsp is None: return None
    if rsp[0]=='stamb': return rsp[2]*rsp[1]**np.arange(T+1)
    if rsp[0]=='arx': return arx_response(rsp[1],rsp[2],psi,T)
    return None

def est_r(x, y, rows, psi, T):
    """Within-window ARX projection on the target: x_t on (1, x_{t-1}, y_t, y_{t-1}, ybar5, ybar22)."""
    Z=np.column_stack([np.ones(len(rows)), x[rows-1], y[rows], y[rows-1],
                       np.array([y[r-5:r].mean() for r in rows]), np.array([y[r-22:r].mean() for r in rows])])
    c=np.linalg.lstsq(Z,x[rows],rcond=None)[0]
    pi={0:c[2],1:c[3]}
    for l in range(1,6): pi[l]=pi.get(l,0)+c[4]/5
    for l in range(1,23): pi[l]=pi.get(l,0)+c[5]/22
    return arx_response(c[1],pi,psi,T)

LAGS=5
def matrices(y, Xr, rows, T):
    H=np.column_stack([np.ones(len(rows)),y[rows-1],np.array([y[r-5:r].mean() for r in rows]),np.array([y[r-22:r].mean() for r in rows])])
    X=np.column_stack([Xr[rows-l,k] for k in range(Xr.shape[1]) for l in range(1,LAGS+1)])
    return H,X

def feature_g(rlist, T):
    G=[]
    for r in rlist:
        for l in range(1,LAGS+1): G.append(None if r is None else row_response(r,l,T))
    return G
