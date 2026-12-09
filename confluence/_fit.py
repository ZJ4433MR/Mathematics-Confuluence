"""Coupled quadratic fit for both reveal orders."""

from itertools import product

import numpy as np

from . import _operators as j
from ._scores import OK, grad, loss, risk

SPECS = {"Integrated": {}}


def derivative(x,mode):
    # tensor (pseudo-outcome, forecast row, coordinate), gradient in forecast coordinates
    G=grad(x,mode)*OK[:,:,None]
    between=G.reshape(32,8,4,-1).sum(2).transpose(1,0,2)
    spread=G.sum(1)[None,:,:]-between.repeat(4,axis=0)
    D=-G/28.-spread*OK[:,:,None]/(28*24)
    return D/max(loss(x,x,mode).mean(),1.e-12)


def scores(g):
    return np.concatenate([derivative(g['x'],k) for k in [0,1]])


def support(g,D,graph):
    v=g['spec' if graph else 'flat']+(2./3*g['k'])*(g['x']-g['m'])
    a=np.einsum('ind,nd->i',D,v)
    h=np.maximum(a,0.);norm=np.linalg.norm(h)
    ell=h/(8*max(norm,1.e-20))
    T=np.einsum('i,ind->nd',ell,D)*g['sx']
    loc=T.sum(0)@g['F'];scale=(T*g['X']).sum()
    resp=(g['W']@g['E']).T@(T@g['F'])
    # Thin unpivoted QR can complete a deficient basis arbitrarily.
    # Score gradients (unlike the IMQ gradients) can lie outside that span.
    P=g['span_projector']
    return (loc@P,scale,resp@P),float(ell@a),ell


def attach(b,obs):
    R=[]
    for k,y in enumerate(b['L']):
        z=np.zeros((2,)+y.shape[1:])
        if k<2:z[k]=obs[k][0][0]
        if k==2:z[0,0]=obs[0][0][1];z[1,1]=obs[1][0][1]
        if k==3:z[0]=obs[0][0][2]
        if k==4:z[1]=obs[1][0][2].T
        R.append(np.concatenate([y,z],axis=0))
    return dict(b,L=R,offset=np.array([a[1] for a in obs]))


def factor(b,gamma):
    h=b['inv'];L=b['L']
    Z=[a*v for a,v in zip(h,L)]
    R=np.concatenate([(j.RATE*b['D'])[None],-j.Hmap(b,Z)],axis=0)
    T=j.invH(b,R,gamma)
    P=[-a*c-np.concatenate([np.zeros_like(z[:1]),z]) for a,c,z in zip(h,j.adj(b,T),Z)]
    v=j.Lmap(b,P)
    assert np.max(abs(v[1:]-v[1:].T))<1.e-8
    return P,v


def solve(b,fac,gamma=4.,eta=.45,weight=2.,bound=.025,curved=True):
    P,v=fac;c=b['offset']-bound
    for mask in product([0.,1.],repeat=2):
        m=np.array(mask);e=eta/j.BETA if curved else 0.
        h=np.r_[np.full(3,e),weight*m];d=np.r_[np.full(3,eta),weight*m*c]
        u=np.linalg.solve(np.eye(5)-h[:,None]*v[1:].T,d+h*v[0])
        a=v[0]+u@v[1:];slack=a[3:]+c
        if not weight or np.min((2*m-1)*slack)>-1.e-10:break
    else:raise ValueError('active set')
    z=[y[0]+np.tensordot(u,y[1:],axes=1) for y in P]
    l=j.Lmap(b,z)
    r=j.Hmap(b,z)+j.RATE*b['D']
    dual=np.r_[eta+e*l[:3],weight*np.maximum(l[3:]+c,0.)]
    err=max(abs(y+w*(vv+t)).max() for y,w,vv,t in zip(z,b['inv'],j.LT(b,dual),j.adj(b,gamma*r)))
    gain=-(sum((y*y/np.maximum(w,1.e-30)).sum() for y,w in zip(z,b['inv']))/2+eta*l[:3].sum()+e*(l[:3]@l[:3])/2+
           gamma/2*((r*r).sum()-j.RATE**2*(b['D']**2).sum())+
           weight/2*((np.maximum(0,l[3:]+c)**2-np.maximum(0,c)**2).sum()))
    assert err<1.e-8 and gain>=-1.e-10,(err,gain)
    return z,(err,gain,int((l[3:]+c>0.).sum()))


def fit(q,z,bt,ct,keys=None):
    G=j.prepare(q,z,bt,ct);logs=[];cache={}
    for i,g in enumerate(G):
        other=G[1-i]
        S=np.vstack([other['W'],g['X'],other['wm']-g['m'],g['a'],g['spec'],g['flat']])
        _,sv,V=np.linalg.svd(S@g['F'],full_matrices=False)
        V=V[sv>1.e-10*sv[0]]
        g['span_projector']=V.T@V
        D=scores(g)
        g['supp']={k:support(g,D,k) for k in [True,False]}
        g['maps']={};g['audit']=[]
        g['base_loss']=np.stack([loss(g['x'],g['x'],k) for k in [0,1]])
    for name in (SPECS if keys is None else keys):
        opts=SPECS[name].copy();graph=opts.pop('graph',True);response=opts.pop('response',True)
        gamma=opts.get('gamma',4.);key=graph,response,gamma
        if key not in cache:
            b=attach(j.block(G,response=response),[g['supp'][graph] for g in G])
            cache[key]=(b,factor(b,gamma))
        b,fac=cache[key]
        sol,diag=solve(b,fac,**opts);logs.append([name,*diag])
        zz=j.Lmap(b,sol)[3:]+b['offset']
        for i,g in enumerate(G):
            M=g['sx']*((sol[3] if not i else sol[4].T)@g['F'].T)
            loc=g['spec' if graph else 'flat']+g['sx']*(sol[i]@g['F'].T)
            c=(loc,b['base'][i]+sol[2][i],M)
            g['maps'][name]=c
            x=g['x'];y=j.proposal(g,x,g['w'],c);base=g['base_loss']
            actual=(np.stack([loss(x,y,k) for k in [0,1]])-base)/base.mean(1,keepdims=True)
            g['audit'].append([name,b['offset'][i],zz[i],risk(actual),np.linalg.norm(loc)/g['s'],c[1]])
    return G,logs


def apply(g,x,w):
    return {name:j.proposal(g,x,w,c) for name,c in g['maps'].items()}
