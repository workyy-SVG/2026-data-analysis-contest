from forecast import out, N, cube,actual,C
import numpy as np
import pandas as pd

o = (N>=60)&(N<=110)
paths = np.load(out/'paths.npy')
def errors(r):
    return 200*abs(r-1)/(r+1)
rows = []
rng = np.random.default_rng(501)
for name in ['specialist','rolling']:
    delta = errors(paths)-errors(actual[o]/cube(name)[o])
    for block in (3,5,10,12):
        idx = ((rng.integers(0,51,(5000,51//block+1,1))+np.arange(block))%51).reshape(5000,-1)[:,:51]
        for j,c in enumerate(C+['all']):
            values = delta.mean((1,2)) if j==3 else delta[:,:,j].mean(1)
            boot = values[idx].mean(1)
            rows.append([name,c,block,values.mean(),(values<0).mean(),*np.quantile(boot,[.025,.975])])
pd.DataFrame(rows,columns=['vs','category','block','difference','win_share','lo','hi']).to_csv(out/'stability.csv',index=False)
# Drop all windows containing a particular September, including overlapping forecasts.
records = []
for year in range(1994,1998):
    month = (year-1989)*12+8
    keep = ~((N[o]<=month)&(month<N[o]+5))
    for model,r in [('V5',paths),('V4',actual[o]/cube('specialist')[o]),('rolling',actual[o]/cube('rolling')[o])]:
        records.append([year,model,keep.sum(),errors(r[keep]).mean()])
pd.DataFrame(records,columns=['excluded_September','model','origins','sMAPE']).to_csv(out/'sensitivity.csv',index=False)
