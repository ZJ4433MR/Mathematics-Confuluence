"""Quartet-based probe location and scale references."""

import numpy as np


def ball(v,r):
    return v*np.minimum(1.,r/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-24))


def shrink(u):
    g=u.reshape(8,4,-1).mean(1)
    d=g.mean(0)
    noise=g.var(0,ddof=1).sum()/8.
    return max(0.,1.-noise/max(d@d,1e-16))*d


def trace(x):
    a=x.reshape(8,4,-1)
    m=a.mean(1)
    return np.square(a-m[:,None,:]).sum()/32+m.var(0,ddof=1).sum()


def fit(Qanti,Zanti,Btime,Ctime):
    q,z=(np.asarray(v[:32],dtype=np.float64) for v in [Qanti,Zanti])
    nb,nc=len(Btime),len(Ctime)
    if min(nb,nc)<1 or q.shape!=z.shape or q.shape!=(32,nb+nc):
        raise ValueError('Two nonempty blocks and eight complete quartets required')
    out=[]
    for y,x,t in [(q[:,nb:],z[:,:nc],Ctime),(q[:,:nb],z[:,nc:],Btime)]:
        t=np.asarray(t,int)
        if np.min(t)<0: raise ValueError('Invalid time')
        H=np.eye(t.max()+1)[t]
        d=y-x
        common=(d@(H/np.maximum(1.,H.sum(0))))[:,t]
        s=np.sqrt(x.var(0).sum())
        if not s>0: raise ValueError('Degenerate refresh spread outside validated domain')
        a=ball(shrink(common)+shrink(d-common),.05*s)
        k=np.sqrt(trace(y)/max(1e-12,trace(x)))-1.
        out.append((a,x.mean(0),s,k))
    return out
