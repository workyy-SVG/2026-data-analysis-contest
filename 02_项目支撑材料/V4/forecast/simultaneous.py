"""Selection-aware interval widths over all pairs in a fixed model library."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'origin_scores.csv')
rng=np.random.default_rng(20261212)
rows=[]
for period,sub in [('all',d),('last15',d[d.origin>='1996-12'])]:
    for block in ([3,5,12] if period=='all' else [5]):
        p=sub.pivot(index='origin',columns='model',values='MASE')
        n=len(p)
        starts=rng.integers(n,size=(10000,-(-n//block),1))
        idx=((starts+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
        counts=np.zeros((len(idx),n))
        np.add.at(counts,(np.arange(len(idx))[:,None],idx),1/n)
        for metric in ['MASE','sMAPE']:
            p=sub.pivot(index='origin',columns='model',values=metric)
            mean=p.mean().to_numpy()
            z=(counts@p.to_numpy()-mean).T
            extreme=np.zeros(len(idx))
            for i in range(len(z)-1):
                dif=z[i]-z[i+1:]
                se=np.maximum(dif.std(1),1.e-12)
                extreme=np.maximum(extreme,(abs(dif)/se[:,None]).max(0))
            crit=np.quantile(extreme,.95)
            i=p.columns.get_loc('media')
            for j,k in enumerate(p.columns):
                if i==j:continue
                mu=mean[j]-mean[i]
                sd=max(1e-12,(z[j]-z[i]).std())
                rows.append([period,metric,block,k,mu,mu-crit*sd,mu+crit*sd,
                     (1+(extreme>=abs(mu)/sd).sum())/10001,int((p[k]>p['media']).sum())])
r=pd.DataFrame(rows,columns='period metric block rival delta lo hi p_adj wins_media'.split())
r.to_csv(out/'simultaneous.csv',index=False)
print(r.groupby(['period','metric','block']).lo.agg(lambda x:(x>0).sum()))
print(r[(r.metric=='MASE')&(r.block==5)&r.rival.isin(['equal','nested','ad_only','seasonal_naive','ref_weighted','two_stage','forest','holt_winters','kernel','joint_var'])].round(5).to_string(index=False))
