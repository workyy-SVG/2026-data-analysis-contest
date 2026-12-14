import locale; locale.setlocale(locale.LC_TIME,"C")
"""Sequential forecast archive. n denotes the count of available monthly observations."""
from models4 import extras
import pandas as pd
import numpy as np
from scipy.special import softmax
from scipy.stats import t
from pathlib import Path
import sys
import warnings

warnings.filterwarnings('ignore',message='X does not have valid feature names')
C=['men','women','jewel']
X=['mail','page','phone','print','service']
df=pd.read_excel(next(Path(sys.argv[1]).glob('附件1*.xlsx')),sheet_name='MonthlyData')
y=df[C].values[:115]
u=np.log(df[X].values[:115])
dates=pd.to_datetime(df.DATE_,format='%b %Y').dt.strftime('%Y-%m')
history={}
records=[]
weights=[]
pool=['media','anchored','hierarchy','tfilter0.01','GP','markov','cat','xgb','lgb','VMD']
logw=np.zeros((5,3,len(pool)))
for n in range(36,116):
    p=extras(np.log(y[:n]),u[:n])
    if n in [60,90,110]:
        yy=y.copy();xx=u.copy()
        yy[n:]*=1.6;xx[n:]+=1
        check=extras(np.log(yy[:n]),xx[:n])
        for k in p:
            np.testing.assert_allclose(check[k],p[k],rtol=1e-10)
    # Only the target newly available at n updates each horizon.
    for h in range(5):
        if n-h-1 in history:
            old=history[n-h-1]
            error=np.log(y[n-1])[:,None]-np.stack([old[k][h] for k in pool],axis=-1)
            logw[h]=.94*logw[h]+t.logpdf(error/.15,df=4)
    w=softmax(logw,axis=-1)
    p['DMA']=(w*np.stack([p[k] for k in pool],axis=-1)).sum(-1)
    for h,c in np.ndindex(5,3):
        weights.append([dates[n-1],h+1,C[c],*w[h,c]])
    p['hybrid']=.75*p['anchored']+.25*p['DMA']
    prev=[k for k in history if k+5<=n]
    for family,keys in [('nested',pool),('tuned',['tfilter0.001','tfilter0.01','tfilter0.05'])]:
        if len(prev)>=8:
            losses=np.array([abs(np.stack([history[k][name] for name in keys])-np.log(y[k:k+5])) for k in prev])
            risk=losses.mean((0,2))
            risk=.5*risk+.5*risk.mean(1,keepdims=True)
            p[family]=np.column_stack([p[keys[j]][:,i] for i,j in enumerate(risk.argmin(0))])
        else:
            p[family]=p[keys[0]]
    p["specialist"]=np.column_stack([p[k][:,i] for i,k in enumerate(["lgb","hierarchy","staff"])])
    keys=pool+["staff","hybrid","tfilter0.001"]
    if len(prev)>=8:
        risk=np.mean([np.abs(np.tanh((np.stack([history[k][name] for name in keys])-np.log(y[k:k+5]))/2)) for k in prev],axis=(0,2))
        p["rolling"]=np.column_stack([p[keys[j]][:,i] for i,j in enumerate(risk.argmin(0))])
    else:
        p["rolling"]=p["media"]
    history[n]=p
    scale=abs(y[12:n]-y[:n-12]).mean(0)
    for model,z in p.items():
        for h,c in np.ndindex(5,3):
            a=y[n+h,c] if n+h<115 else np.nan
            b=np.exp(z[h,c])
            records.append([model,n,dates[n-1],dates[n+h],h+1,C[c],a,b,abs(a-b)/scale[c],200*abs(a-b)/(a+b)])
o=pd.DataFrame(records,columns='model n origin target h category y pred MASE sMAPE'.split())
o.to_csv('prefix4.csv',index=False)
