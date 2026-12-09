"""Quartet-held-out score derivatives and distances."""

import numpy as np
from scipy.spatial.distance import cdist

MASK = np.arange(32) // 4
OK = MASK[:, None] != MASK[None, :]


def D(x,y,mode):
    return cdist(x,y,'euclidean' if mode==0 else 'cityblock')


def spread(d):
    # For outcome i the other seven quartets provide 28 predictions.
    # Compare only members of distinct remaining quartets, 28*24 ordered pairs.
    v=d*OK
    exc=v.sum(1).reshape(8,4).sum(1)
    return .5*(v.sum()-2*exc.repeat(4))/(28*24)


def loss(x,p,j):
    return (D(x,p,j)*OK).sum(1)/28.-spread(D(p,p,j))


def grad(x,j):
    dx=x[:,None,:]-x[None,:,:]
    return dx/np.maximum(np.linalg.norm(dx,axis=-1,keepdims=True),1.e-15) if j==0 else np.sign(dx)


def risk(z):return np.sqrt((np.maximum(0.,z)**2).mean(axis=(-1,-2)))
