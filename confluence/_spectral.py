"""Spectral shrinkage of paired probe residuals."""

from functools import lru_cache

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import isotonic_regression


@lru_cache(maxsize=256)
def spaces(t):
    t=np.asarray(t);n=len(t)
    _,j=np.unique(t,return_inverse=True)
    U=np.eye(j.max()+1)[j];U=U/np.sqrt(U.sum(0))
    V=null_space(U.T)
    i=np.where(np.diff(t)==1)[0]
    D=np.eye(n)[i]-np.eye(n)[i+1]
    out=[]
    for M in [U,V]:
        if not M.shape[1]:continue
        Z=D@M
        h,A=np.linalg.eigh(Z.T@Z)
        # Eigenvalues of a subgraph of a path lie in [0,4].
        # Resolve repeated eigenvalues exactly on bin boundaries consistently.
        k=np.searchsorted([.0000001,.16,.64,2.0],np.round(h,10),side='right')
        out.append([M@A[:,k==r] for r in np.unique(k)])
    return out


def spectral(delta,t):
    z=delta.reshape(8,4,-1).mean(1)
    raw=np.zeros(z.shape[1]);mono=raw.copy();full=raw.copy();terms=[]
    for parts in spaces(tuple(t)):
        h=[];b=[];proj=[]
        for M in parts:
            Y=z@M;mu=Y.mean(0)
            a=mu@mu;var=Y.var(0,ddof=1).sum()/8
            h.append(a);b.append(a-var);proj.append(mu@M.T)
        h=np.array(h);b=np.array(b);A=np.array(proj)
        w=np.maximum(h,1.e-24);u=b/w
        v=isotonic_regression(u,weights=w,increasing=False).x.clip(0.,1.)
        raw+=u.clip(0.,1.)@A;mono+=v@A
        full+=np.clip(b.sum()/max(h.sum(),1.e-24),0.,1.)*A.sum(0)
        terms.extend(zip(h,b,v))
    return mono,raw,full,terms
