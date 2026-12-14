"""Ablation on the final predictor, paired by origin. No future labels in fitting."""
from core import *
events=pd.read_csv(old/'audit/model_panel.csv')
from scipy.stats import pearsonr
from itertools import combinations


features=events.set_index(['origin','category']).sort_index()
def matrix(key):
    return features[key].unstack()[C].values[N-1]
source={'feedback':matrix('feedback')[:,:,None],'activity':matrix('activity')[:,:,None],
        'market':(matrix('market')[:,:,None]==np.arange(4)).astype(float)}
keys=list(source)
source['all']=np.concatenate(list(source.values()),axis=2)
for a,b in combinations(keys,2):
    source[a+'+'+b]=np.concatenate([source[a],source[b]],axis=2)
for k in keys:
    for lag in [1,2,3]:
        source[k+str(lag)]=np.pad(source[k][:-lag],((lag,0),(0,0),(0,0)))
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

# Re-select an expert from six learners at each origin using completed paths.
d=pd.read_csv(src/'prefix4.csv')
models=['xgb','lgb','staff','anchored','media','hierarchy']
pool=np.stack([d[d.model==m].pivot(index=['n','h'],columns='category',values='pred')[C].values.reshape(-1,5,3) for m in models])
v7=np.load(old/'forecast.npy')
choices=np.concatenate([v7[None],np.sqrt(pool*v7)],axis=0)
loss=sm(actual,choices)
nested=v7.copy()
trace=[]
for i in np.flatnonzero(o|(N==115)):
    j=i-4
    assert N[j-1]+5==N[i]
    winners=loss[:,:j].mean((1,2)).argmin(0)
    for c,k in enumerate(winners):
        nested[i,:,c]=choices[k,i,:,c]
        trace.append([N[i],N[j-1],C[c],(['baseline']+models)[k]])
save(trace,'n last_train category selected','nested_trace')
np.save(out/'nested.npy',nested)
def diff(label,v):
    delta=v-base
    return [label,v.mean(),delta.mean(),*np.quantile(delta[blocks].mean(1),[.025,.975]),int((delta<0).sum())]
v4=d[d.model=='specialist'].pivot(index=['n','h'],columns='category',values='pred')[C].values.reshape(-1,5,3)
paired=[diff(name,sm(actual[o],q[o]).mean((1,2))) for name,q in [('V4',v4),('V7',v7),('nested',nested)]]
cf=df.groupby(['model','n']).sMAPE.mean().unstack()
change=(cf.loc['joint']-cf.loc['own']).values
paired.append(['joint_vs_own',cf.loc['joint'].mean(),change.mean(),*np.quantile(change[blocks].mean(1),[.025,.975]),int((change<0).sum())])
save(paired,'comparison sMAPE delta lo hi wins','paired')
# One-step forecasts with only previous month's available resources.
def stock(x):
    z=x.copy()
    for i in range(1,len(x)):z[i]=.5*(x[i]+z[i-1])
    return z
tests=[]
for n in range(60,115):
    prev=hist[:n]
    mem=stock(prev)
    for name,z in [('lag',np.log(prev)),('adstock',np.log(mem)),('hill',mem/(mem+np.median(mem,axis=0)))]:
        z=(z-z[:-1].mean(0))/z[:-1].std(0)
        t=np.arange(1,n+1)
        a=np.c_[np.eye(12)[t%12],t/12,z]
        coeff=np.linalg.solve(a[:-1].T@a[:-1]+np.diag([0]*13+[3]*5),a[:-1].T@series[1:n])
        tests.append([n,name,*sm(sales[n],np.exp(a[-1]@coeff))])
save(tests,'n model men women jewel','lag_tests')
# Rolling partial associations of residuals, not demand cross-price elasticities.
roll=[]
for n in range(36,116):
    v=np.c_[np.eye(12)[np.arange(n)%12],np.arange(n)/12,np.log(hist[:n])]
    e=series[:n]-v@np.linalg.lstsq(v,series[:n],rcond=None)[0]
    precision=np.linalg.pinv(np.cov(e[-36:].T))
    roll.append([n,*[-precision[i,j]/np.sqrt(precision[i,i]*precision[j,j]) for i,j in combinations(range(3),2)]])
save(roll,'n MW MJ WJ','rolling')
# September scenarios based solely on already completed September outcomes.
rows=[]
for i in np.flatnonzero(o):
    for h in np.flatnonzero((N[i]+np.arange(5))%12==8):
        t=N[i]+h
        ix=np.flatnonzero((N[:i]+h<t)&(N[:i]+h<N[i])&((N[:i]+h)%12==8))
        if len(ix)==0:continue
        shock=np.minimum(1,(actual[ix,h]/pred[ix,h]).min(0))
        for name,ratio in [('fixed',1),('mild',.9+.1*shock),('severe',shock)]:
            rows.append([N[i],1989+t//12,h+1,name,*sm(actual[i,h],pred[i,h]*ratio)])
save(rows,'n year h method men women jewel','september_tests')
# Prospective scale tuning via completed calibration windows only.
trials=[]
for q in [.8,.95]:
    history=[]
    for i in range(47,75):
        z=err[24:i-4]
        k=int(np.ceil(q*(len(z)+1)))-1
        radius=np.sort(abs(np.expm1(z/2)),axis=0)[k]
        factors=np.array([.8,.9,1.,1.1])
        selected=2
        if len(history)>=10:
            past=np.array(history[:-4])
            valid=past[:,:,0].mean(0)>=q
            if valid.any():selected=np.argmin(np.where(valid,past[:,:,2].mean(0),np.inf))
        scores=[]
        for f0 in factors:
            r=radius*f0
            lo=pred[i]*np.maximum(0,1-r)**2
            hi=pred[i]*(1+r)**2
            penalty=2/(1-q)*(np.maximum(lo-actual[i],0)+np.maximum(actual[i]-hi,0))
            scores.append([((actual[i]>=lo)&(actual[i]<=hi)).mean(),((hi-lo)/pred[i]).mean(),(hi-lo+penalty).mean()])
        history.append(scores)
        trials.append([N[i],q,factors[selected],*scores[selected]])
save(trials,'n q scale marginal relative_width winkler','adaptive')
