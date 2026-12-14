"""Ablation on the final predictor, paired by origin. No future labels in fitting."""
from common import *
from scipy.stats import pearsonr
from itertools import combinations

pred=np.load(out/'forecast.npy')
features=events.set_index(['origin','category']).sort_index()
def matrix(key):
    return features[key].unstack()[C].values[N-1]
source={'feedback':matrix('feedback')[:,:,None],'activity':matrix('activity')[:,:,None],
        'market':(matrix('market')[:,:,None]==np.arange(4)).astype(float)}
source['all']=np.concatenate(list(source.values()),axis=2)
err=np.log(actual/pred)
rng=np.random.default_rng(710)
blocks=((rng.integers(51,size=(5000,11,1))+np.arange(5))%51).reshape(5000,-1)[:,:51]
def adjust(x):
    result=pred.copy()
    for i in np.flatnonzero(o):
        for j in range(3):
            v=x[:i-4,j]
            center=v.mean(0)
            scale=np.maximum(v.std(0),.01)
            z=(v-center)/scale
            target=np.clip(err[:i-4,:,j],-.4,.4)
            coeff=np.linalg.solve(z.T@z+20*np.eye(z.shape[1]),z.T@target)
            result[i,:,j]*=np.exp(np.clip((x[i,j]-center)/scale@coeff,-.15,.15))
    return result
scale=np.array([abs(sales[12:n]-sales[:n-12]).mean(0) for n in N])
base=sm(actual[o],pred[o]).mean((1,2))
rows=[]
for name,y in [('base',pred)]+[(k,adjust(v)) for k,v in source.items()]:
    change=sm(actual[o],y[o]).mean((1,2))-base
    rows.append([name,(abs(actual-y)/scale[:,None])[o].mean(),sm(actual[o],y[o]).mean(),
                 change.mean(),*np.quantile(change[blocks].mean(1),[.025,.975]),int((change<0).sum())])
save(rows,'source MASE sMAPE delta lo hi wins','final_ablation')
# Compare truly univariate seasonal trend against own and cross-category corrections.
series=np.log(sales)
t=np.arange(len(sales))
d=np.c_[np.eye(12)[t%12],t/12,np.log(hist)]
residual=series-d@np.linalg.lstsq(d,series,rcond=None)[0]
pairs=[]
for a,b in combinations(range(3),2):
    cov=np.cov(residual.T)
    precision=np.linalg.inv(cov)
    corr=pearsonr(residual[:,a],residual[:,b]).statistic
    partial=-precision[a,b]/np.sqrt(precision[a,a]*precision[b,b])
    idx=((rng.integers(115,size=(5000,24,1))+np.arange(5))%115).reshape(5000,-1)[:,:115]
    r=residual[idx]
    r-=r.mean(1,keepdims=True)
    draws=(r[:,:,a]*r[:,:,b]).sum(1)/np.sqrt((r[:,:,a]**2).sum(1)*(r[:,:,b]**2).sum(1))
    pairs.append([C[a],C[b],corr,partial,*np.quantile(draws,[.025,.975])])
save(pairs,'first second residual_corr partial_corr lo hi','pairs')
rows=[]
for i in np.flatnonzero(o):
    n=N[i]
    design=np.c_[np.eye(12)[np.arange(n+5)%12],np.arange(n+5)/12]
    trend=design@np.linalg.lstsq(design[:n],series[:n],rcond=None)[0]
    r=series[:n]-trend[:n]
    for name in ['own','joint']:
        for j in range(3):
            v=r if name=='joint' else r[:,[j]]
            for h in range(1,6):
                z=v[:-h]
                coef=np.linalg.solve(z.T@z+.1*np.eye(z.shape[1]),z.T@r[h:,j])
                y=np.exp(trend[n+h-1,j]+v[-1]@coef)
                a=actual[i,h-1,j]
                rows.append([name,n,h,C[j],y,abs(a-y)/scale[i,j],sm(a,y)])
save(rows,'model n h category pred MASE sMAPE','cross_forecasts')
df=pd.DataFrame(rows,columns='model n h category pred MASE sMAPE'.split())
df.groupby('model')[['MASE','sMAPE']].mean().to_csv(out/'cross_compare.csv')
# Marginal alternatives. Keep existing release unless width, coverage and score all pass.
rows=[]
for i in range(47,75):
    for q in [.8,.95]:
        z=err[24:i-4]
        k=int(np.ceil(q*(len(z)+1)))-1
        for name,x in [('log',z),('relative',np.expm1(z)),('sqrt',np.expm1(z/2))]:
            r=np.sort(abs(x),axis=0)[k]
            a,b=(np.exp(-r),np.exp(r)) if name=='log' else (np.maximum(0,1-r),1+r)
            if name=='sqrt':
                a,b=a**2,b**2
            lo,hi=pred[i]*a,pred[i]*b
            hit=(actual[i]>=lo)&(actual[i]<=hi)
            score=hi-lo+2/(1-q)*(np.maximum(0,lo-actual[i])+np.maximum(0,actual[i]-hi))
            rows.append([N[i],name,q,hit.mean(),((hi-lo)/pred[i]).mean(),score.mean(),lo.min()])
save(rows,'n method q coverage width winkler min_lo','interval_trials')
f=pd.read_csv(out/'interval_trials.csv')
f.groupby(['method','q'])[['coverage','width','winkler']].mean().to_csv(out/'interval_comparison.csv')
# Retain every forecast error in the final evaluation, including difficult months.
save([[N[i],h+1,C[j],actual[i,h,j],pred[i,h,j],abs(actual[i,h,j]-pred[i,h,j])/scale[i,j],sm(actual[i,h,j],pred[i,h,j])]
      for i in np.flatnonzero(o) for h,j in np.ndindex(5,3)],'n h category actual pred MASE sMAPE','final_oof')
