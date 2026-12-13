"""Paired circular block bootstrap over whole forecast origins, max-t bands."""
import numpy as np
import pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parent

def inference(d):
    table=[]
    rng=np.random.default_rng(20261212)
    for label,sub in [('all',d),('last15',d[d.origin>='1996-12'])]:
        for metric in ['MASE','sMAPE']:
            p=sub.groupby(['origin','model'])[metric].mean().unstack()
            n=len(p)
            for block in ([3,5,12] if label=='all' else [5]):
                starts=rng.integers(n,size=(10000,-(-n//block),1))
                sample=((starts+np.arange(block))%n).reshape(10000,-1)[:,:n]
                counts=np.zeros((len(sample),n))
                np.add.at(counts,(np.arange(len(sample))[:,None],sample),1/n)
                for anchor in ['nested','equal','seasonal_naive','media']:
                    diff=p.subtract(p[anchor],axis=0).drop(columns=anchor)
                    mu=diff.mean().to_numpy()
                    centered=counts@diff.to_numpy()-mu
                    sd=np.maximum(1e-12,centered.std(0))
                    extreme=np.max(abs(centered)/sd,axis=1)
                    critical=np.quantile(extreme,.95)
                    l,u=np.quantile(centered,[.025,.975],axis=0)
                    for j,k in enumerate(diff.columns):
                        table.append([label,metric,block,anchor,k,mu[j],mu[j]-u[j],mu[j]-l[j],
                           mu[j]-critical*sd[j],mu[j]+critical*sd[j],int((diff[k]<0).sum()),
                           (1+(extreme>=abs(mu[j])/sd[j]).sum())/(1+len(extreme))])
    r=pd.DataFrame(table,columns='period metric block anchor model difference lo hi sim_lo sim_hi wins adjusted_p'.split())
    r.to_csv(out/'inference.csv',index=False)
    d.groupby(['model','origin'],as_index=False)[['MASE','sMAPE']].mean().to_csv(out/'origin_scores.csv',index=False)
if __name__=='__main__':inference(pd.read_csv(out/'all_oof.csv'))


