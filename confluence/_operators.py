"""Coordinated response operators and second-block projection."""

import numpy as np
from scipy.spatial.distance import cdist

from ._reference import ball, fit as moments
from ._scores import OK
from ._spectral import spectral

N = 32
TAU = 0.25
BETA = 0.0025
RATE = 0.125


def force(a,b,h2):
    c=OK*(1.+cdist(a,b,'sqeuclidean')/h2)**(-1.5)/28.
    return c@b-c.sum(1,keepdims=True)*a


def prepare(q,z,bt,ct):
    q=np.asarray(q[:N],float);z=np.asarray(z[:N],float)
    old=moments(q,z,bt,ct)
    nb=len(bt);nc=len(ct);swap=np.arange(N)^1
    G=[]
    for j,(x,y,w,ts) in enumerate([(z[:,:nc],q[:,nb:],q[swap,:nb],ct),(z[:,nc:],q[:,:nb],q[swap,nb:],bt)]):
        a,m,s,k=old[j];spec,_,flat,_=spectral(y-x,ts)
        sw=np.sqrt(w.var(0).sum());sx=np.sqrt(y.var(0).sum())
        g=dict(w=w,x=x,y=y,wm=w.mean(0),m=m,s=s,sw=sw,sx=sx,k=k,a=a,spec=spec,flat=flat)
        g.update(W=(w-w.mean(0))/sw,X=(x-m)/sx,Y=(y-y.mean(0))/sx)
        g['pilot']=x+a+(2*k/3)*(x-m)
        G.append(g)
    p=np.c_[G[0]['w'],G[0]['pilot']];r=np.c_[G[1]['pilot'],G[1]['w']]
    h2=q.var(0).sum()
    for j,(s,t,sl) in enumerate([(p,r,slice(nb,None)),(r,p,slice(None,nb))]):
        g=G[j];own=force(s,s,h2)
        g['f']=np.zeros((3,N,len(g['m'])))
        g['f'][j]=(own-force(s,q,h2))[:,sl]/g['sx']
        g['f'][2]=(own-force(s,t,h2))[:,sl]/g['sx']
    # Orthonormal basis of the observable subspaces, diagonalize each reveal Gram.
    for j,g in enumerate(G):
        h=G[1-j]
        span=np.vstack([g['W'],h['X'],h['Y'],h['f'].reshape(-1,len(h['m'])),h['spec'],h['flat']])
        # Forces are sums of the two centered blocks and location vectors.
        S=np.vstack([g['W'],h['X'],g['wm']-h['m'],h['a'],h['spec'],h['flat']])
        V=np.linalg.qr(S.T,mode='reduced')[0]
        Z=g['W']@V
        lam,U=np.linalg.eigh(Z.T@Z/N)
        g['E']=V@U;g['lam']=lam.clip(0.)
        assert np.linalg.norm(span-(span@g['E'])@g['E'].T)<1.e-7*(1+np.linalg.norm(span))
    for j,g in enumerate(G):
        F=G[1-j]['E'];g['F']=F
        u=g['W']@g['E'];x=g['X']@F;y=g['Y']@F
        g['var']=(x*x).sum()/N
        J=np.eye(N)-OK/28.
        g['ctrl']=u.T@(J@(x-y))/N;g['raw']=u.T@(J@x)/N
        f=g['f']@F
        g['L']=(f.mean(1),np.einsum('ind,nd->i',f,x)/N,(u.T@f)/N)
    return G


def block(G,control=True,scale=True,response=True,freeze=False,pair=True,direct=True):
    a,b=G;U=a['lam'][:,None];V=b['lam'][None,:]
    C,H=[g['ctrl' if control else 'raw'] for g in G];H=H.T
    base=np.array([g['k']*2/3 if scale else 0. for g in G])
    d=(1+base[0])*C-(1+base[1])*H
    # rows of L are PQ, RQ, PR; coefficients share the B-by-C orientation.
    mask=np.array([direct,direct,pair],float)
    L=[a['L'][0],b['L'][0],np.column_stack([a['L'][1],b['L'][1]]),a['L'][2],b['L'][2].transpose(0,2,1)]
    L=[z*mask.reshape((-1,)+(1,)*(z.ndim-1)) for z in L]
    inv=[1.,1.,np.array([(1./(1.5*g['var']) if scale and not freeze else 0.) for g in G]),
         float(response)/(TAU+U),float(response)/(TAU+V)]
    return dict(L=L,inv=inv,base=base,D=d,A=U,B=V,C=np.stack([C,-H]))


def Hmap(b,z):
    return z[3]*b['A']-z[4]*b['B']+np.einsum('...k,kij->...ij',z[2],b['C'])


def adj(b,T):
    return [0.,0.,np.einsum('...ij,kij->...k',T,b['C']),T*b['A'],-T*b['B']]


def LT(b,u):
    return [np.tensordot(u,k,axes=(-1,0)) for k in b['L']]


def Lmap(b,z):
    return sum(np.tensordot(y,k,axes=(list(range(y.ndim-k.ndim+1,y.ndim)),list(range(1,k.ndim)))) for y,k in zip(z,b['L']))


def invH(b,X,gamma):
    # Invert I/gamma+H W^{-1} H* by diagonalizing the tensor sum,
    # then removing the two scale directions with Woodbury.
    if not gamma:return X*0.
    h=b['inv']
    diag=1/(1/gamma+b['A']**2*h[3]+b['B']**2*h[4])
    V=b['C']*np.sqrt(h[2])[:,None,None]
    T=diag*X;Z=V*diag
    gram=np.eye(2)+np.einsum('kij,lij->kl',V,Z)
    coef=np.linalg.solve(gram,np.einsum('kij,nij->kn',V,T))
    return T-np.einsum('kn,kij->nij',coef,Z)


def proposal(g,x,w,c):
    loc,r,M=c
    shift=(r*(x-g['m'])+((w-g['wm'])/g['sw']@g['E'])@M)
    return x+ball(ball(loc,.085*g['s'])+ball(shift,.035*g['s']),.085*g['s'])
