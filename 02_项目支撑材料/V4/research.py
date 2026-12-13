"""Walk-forward experiments, isolated from the frozen submission."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, hstack

from pathlib import Path

C=['men','women','jewel']
X=['mail','page','phone','print','service']
e=pd.read_csv('events.csv')
sales=e.pivot(index='origin',columns='category',values='sales')[C]
y=np.log(sales.values)
t=pd.read_csv('forecast/selected_oof.csv')
cols=pd.MultiIndex.from_product([range(1,6),C])
def panel(field):
    return t.pivot(index='origin',columns=['h','category'],values=field)[cols].values.reshape(-1,5,3)
pred=panel('pred')
truth=panel('y')
errors=np.log(truth/pred)
rng=np.random.default_rng(20261213)

def save(name,rows,keys):
    result=pd.DataFrame(rows,columns=keys.split())
    result.to_csv(name+'.csv',index=False)
    return result

def design(n):
    i=np.arange(n)
    return np.column_stack([np.eye(12)[i%12],i/12])

def quantile(d,v,q):
    # Exact pinball loss via nonnegative residual parts
    n,p=d.shape
    fit=linprog(np.r_[np.zeros(p),np.full(n,q),np.full(n,1-q)],
        A_eq=hstack([d,eye(n),-eye(n)]),b_eq=v,
        bounds=[(None,None)]*p+[(0,None)]*(2*n),method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x[:p]

def breaks(z,step):
    n=len(z)
    i=np.arange(n+5)
    x=design(n+5)
    best=np.inf
    for k in [None,*range(24,n-17,3)]:
        a=x if k is None else np.c_[x,(i>=k) if step else np.maximum(i-k,0)/12]
        b=np.linalg.lstsq(a[:n],z,rcond=None)[0]
        score=n*np.log(np.mean((z-a[:n]@b)**2))+(a.shape[1]+int(k is not None))*np.log(n)
        if score<best:
            best=score
            output=(a[n:]@b,k)
    return output

points=[]
pin=[]
changes=[]
for n in [*range(60,111),115]:
    o=sales.index[n-1]
    i=n-60
    past=y[:n]
    d=design(n+5)
    qlevels=[.025,.1,.5,.9,.975]
    raw=np.array([[d[n:]@quantile(d[:n],v,q) for v in past.T] for q in qlevels]).transpose(0,2,1)
    qu=np.exp(np.sort(raw,axis=0))
    z=pred[i] if n<115 else pd.read_csv(next(Path('submission').glob('附件5*')))[C].values
    forecasts={'specialist':z,'median':qu[2],'median_mix':.85*z+.15*qu[2]}
    for step,name in [(True,'step'),(False,'slope')]:
        fits=[breaks(v,step) for v in past.T]
        forecasts[name]=np.exp(np.stack([x[0] for x in fits],axis=1))
        for k,(_,j) in zip(C,fits):
            changes.append([o,name,k,sales.index[j] if j is not None else 'none'])
    # Shrink local residuals. Use only fully observed five-month paths.
    history=errors[:max(i-4,0)]
    correction=np.zeros((5,3))
    if len(history)>=6:
        correction=np.median(history[-12:],axis=0)
    # Collapse overlapping target months before estimating category bias.
    realized=t[t.target<=o].copy()
    pooled=realized.assign(log_error=np.log(realized.y/realized.pred)).groupby(
        ['target','category']).log_error.median().unstack().reindex(columns=C)
    offset=pooled.median().fillna(0).values*len(pooled)/(len(pooled)+24)
    forecasts['category']=z*np.exp(offset)
    forecasts['relative']=z*np.exp(offset-offset.mean())
    forecasts['bias']=z*np.exp(.2*correction)
    forecasts['smooth']=z*np.exp(.2*correction.mean(0))
    forecasts['break_mix']=.8*z+.1*(forecasts['step']+forecasts['slope'])
    scale=abs(sales.values[12:n]-sales.values[:n-12]).mean(0)
    for h,c in np.ndindex(5,3):
        a=truth[i,h,c] if n<115 else np.nan
        pin.append([o,h+1,C[c],a,*qu[:,h,c],int((np.diff(raw[:,h,c])<0).any())])
        for label,arr in forecasts.items():
            v=arr[h,c]
            points.append([o,h+1,C[c],label,v,a,abs(v-a)/scale[c],200*abs(v-a)/(v+a)])
save('breakpoints',changes,'origin model category change')
qr=save('quantiles',pin,'origin h category y q025 q10 median q90 q975 crossed')
pt=save('experiments',points,'origin h category model pred y MASE sMAPE')
scored=pt.dropna()
summary=[]
for period,g in [('all',scored),('late',scored[scored.origin>='1996-12']),('July',scored[scored.origin.str.endswith('07')])]:
    a=g.pivot_table(index='origin',columns='model',values='MASE')
    ix=(rng.integers(0,len(a),(3000,(len(a)+4)//5,1))+np.arange(5)).reshape(3000,-1)[:,:len(a)]%len(a)
    for k in a:
        delta=(a[k]-a.specialist).values
        summary.append([period,k,a[k].mean(),g[g.model==k].sMAPE.mean(),(delta<0).sum(),*(np.quantile(delta[ix].mean(1),[.025,.975]) if len(a)>=10 else [np.nan,np.nan])])
save('accuracy',summary,'period model MASE sMAPE wins low high')
# Joint calibration using complete, correlated paths; no future denominators.
bands=[]
future=[]
for i in range(23,52):
    past=errors[:i-4] if i<51 else errors
    o=sales.index[59+i] if i<51 else sales.index[-1]
    v=pred[i] if i<51 else z
    rms=np.sqrt(np.mean(past**2,axis=0))
    for kind,weight in [('uniform',np.ones((5,3))),('pooled',np.broadcast_to(rms.mean(0),(5,3))),('rms',rms)]:
        scores=np.sort(np.max(abs(past)/weight,axis=(1,2)))
        for level in [.8,.95]:
            radius=scores[int(np.ceil((len(scores)+1)*level))-1]*weight
            lo,hi=v*np.exp(-radius),v*np.exp(radius)
            hit=int((abs(errors[i])<=radius).all()) if i<51 else None
            bands.append([o,kind,level,len(scores),hit,((hi-lo)/v).mean()])
            if i==51:
                for h,c in np.ndindex(5,3):
                    future.append([kind,level,h+1,C[c],lo[h,c],hi[h,c]])
save('joint_compare',bands,'origin method level n hit relative_width')
save('joint_future',future,'method level h category lower upper')
# Block bootstrap of coefficients in conditional log-response models, with lead placebo
u=np.log(e[e.category=='men'][X].values)
rows=[]
for lag in [-1,0,1]:
    j=np.arange(1,114)
    a=np.c_[design(115)[j],u[j-lag]]
    b=y[j]
    beta=np.linalg.lstsq(a,b,rcond=None)[0][-5:]
    idx=(rng.integers(0,len(j),(1000,10,1))+np.arange(12)).reshape(1000,-1)[:,:len(j)]%len(j)
    boot=np.array([np.linalg.lstsq(a[t],b[t],rcond=None)[0][-5:] for t in idx if np.linalg.matrix_rank(a[t])==a.shape[1]])
    for k,c in np.ndindex(5,3):
        rows.append([lag,X[k],C[c],beta[k,c],*np.quantile(boot[:,k,c],[.025,.975]),len(boot)])
save('bootstrap',rows,'lag input category estimate low high draws')
summary=[]
for level,low,high in [(80,'q10','q90'),(95,'q025','q975')]:
    subset=qr.dropna()
    ratio=(subset[high]-subset[low])/subset['median']
    summary.append([level,subset.y.between(subset[low],subset[high]).mean(),ratio.mean(),subset.crossed.sum()])
save('quantile_check',summary,'level coverage width crossings')
rows=[]
for i in range(23,51):
    a=abs(errors[i])
    h,c=np.unravel_index(a.argmax(),a.shape)
    rows.append([sales.index[59+i],sales.index[60+i+h],C[c],a[h,c],pred[i,h,c],truth[i,h,c]])
save('max_error',rows,'origin target category abs_log pred actual')
