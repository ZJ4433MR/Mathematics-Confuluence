import numpy as np
from scipy.spatial.distance import pdist
def dist(x,y):
    return np.maximum(0.,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T)
def off(x):return (x.sum()-np.trace(x))/(len(x)*(len(x)-1))
def kernel(x,y,h):
    D=dist(x,y);z=D/h**2
    K=(np.exp(-2*z)+np.exp(-.5*z)+np.exp(-.125*z))/3.
    return np.array([off(K)*1e6,K.mean()*1e6,-off(np.sqrt(D))*1e3])
def score(x,t):
    n,p=x.shape
    es=np.linalg.norm(x-t,axis=1).mean()-.5*pdist(x).mean()
    crps=abs(x-t).mean()-((2*np.arange(n)+1-n)[:,None]*np.sort(x,axis=0)).sum()/(p*n*(n-1))
    return es,crps,np.sqrt(np.square(x.mean(0)-t).mean())
def unpack(d):
    nb,nc=len(d['Btime']),len(d['Ctime'])
    return [(d['P'][:,nb:],d['P'][:,:nb],d['actual'][:,:nc],d['truth'][:nb],d['truth'][nb:]),
            (d['R'][:,:nb],d['R'][:,nb:],d['actual'][:,nc:],d['truth'][nb:],d['truth'][:nb])]
