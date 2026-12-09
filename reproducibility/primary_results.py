"""Recompute the primary CSDI comparison from archived paired task scores."""

from pathlib import Path

import numpy as np
import pandas as pd

cols = ["path", "cross", "ES_BC", "ES_CB", "CRPS_BC", "CRPS_CB"]


def weights(sub=False,factor=1,B=10000):
 rng=np.random.default_rng(20261209 if sub else 20261208)
 sizes=[30,18,16] if sub else [149,90,80]
 parts=[2,2,1] if sub else [6,5,4]
 W=[]
 for k,n,l in zip(['fr','ett','aq'],sizes,parts):
  m=n//4 if k=='aq' else n
  r=int(np.ceil(l*factor))
  w=np.zeros((B+1,n));w[0]=1
  for j in range(n//m):
   start=rng.integers(m,size=(B,(m+r-1)//r))
   ix=(start[:,:,None]+np.arange(r)).reshape(B,-1)[:,:m]%m+j*m
   np.add.at(w[1:],(np.arange(B)[:,None],ix),1)
  assert np.all(w.sum(1)==n)
  W.append(w/n)
 return W


def collapse(df):
 index=['domain','index','checkpoint','mask','method']
 assert not df.duplicated(index+['direction']).any()
 a=df.set_index(index+['direction'])[['path','cross','ES','CRPS']].unstack()
 assert not a.isna().any().any()
 o=pd.DataFrame({k:a[k].mean(axis=1) for k in ['path','cross']})
 for k in ['ES','CRPS']:
  for j in ['BC','CB']:o[k+'_'+j]=a[k][j]
 return o.reset_index().groupby(['domain','method','index'])[cols].mean()


def compare(a,b):
 diff=a-b
 assert (b[:,2:]>0).all()
 diff[:,2:]=a[:,2:]/b[:,2:]-1
 return diff


def interval(x):
 return np.array([x[0],*np.quantile(x[1:],[.025,.975],axis=0)])


def main():
    path = Path(__file__).resolve().parent / "results" / "paired.csv.gz"
    data = pd.read_csv(path)
    score_table = collapse(data[data.method.isin(["B0", "Center"])])
    results = []
    reductions = []
    for dataset, w in zip(["fr", "ett"], weights()[:2]):
        base = w @ score_table.loc[(dataset, "B0")].sort_index().to_numpy()
        corrected = w @ score_table.loc[(dataset, "Center")].sort_index().to_numpy()
        delta = compare(corrected, base)
        print(dataset, "path reductions (%)", 100 * (1 - corrected[0, :2] / base[0, :2]))
        results.append(delta)
        reductions.append((base[0, :2], corrected[0, :2]))
    base, corrected = np.mean(reductions, axis=0)
    print("CSDI path reductions (%)", 100 * (1 - corrected / base))
    estimates = interval(np.mean(results, axis=0))
    for i, metric in enumerate(cols):
        values = estimates[:, i] * (1 if i < 2 else 100)
        print(f"{metric}: {values[0]:.3f} [{values[1]:.3f}, {values[2]:.3f}]")


if __name__ == "__main__":
    main()
