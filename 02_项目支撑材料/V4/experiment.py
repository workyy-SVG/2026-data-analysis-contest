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
pd.DataFrame(weights,columns=['origin','h','category']+pool).to_csv('dma_weights.csv',index=False)
d=o[o.n.between(60,110)]
ref=pd.read_csv('forecast/selected_oof.csv')
keys=['origin','h','category']
np.testing.assert_allclose(d[d.model=='media'].set_index(keys).sort_index().pred,ref.set_index(keys).sort_index().pred,rtol=1e-7)
for name,sub in [('all',d),('late',d[d.n>=96]),('July',d[d.n%12==7])]:
    scores=sub.groupby('model')[['MASE','sMAPE']].mean().join(sub.pivot_table(index='model',columns='category',values='sMAPE'))
    scores.sort_values('MASE').to_csv('score4_'+name+'.csv')
d.groupby(['model','category','h'])[['MASE','sMAPE']].mean().to_csv('steps4.csv')
d.assign(month=d.target.str[-2:]).groupby(['model','month'])[['MASE','sMAPE']].mean().to_csv('month4.csv')

# Freeze the historical control separately before routing V4 through allocation.
import shutil
root=Path('forecast')
frozen=Path('control')
frozen.mkdir()
for name in ['selected_oof','interval_oof','interval_h','interval_category']:
    shutil.copy(root/(name+'.csv'),frozen)
for path in root.glob('附件*.csv'):
    shutil.copy(path,frozen)
chosen='specialist'
test=d[d.model==chosen].drop(columns=['model','n'])
test.to_csv(root/'selected_oof.csv',index=False)
o[o.n==115][['model','h','category','pred']].to_csv('future4.csv',index=False)
rows=[]
for n in [*range(60,111),115]:
    for h,c in np.ndindex(5,3):
        known=[abs(np.log(y[k+h,c])-history[k][chosen][h,c]) for k in range(36,n-h)]
        pred=np.exp(history[n][chosen][h,c])
        a=y[n+h,c] if n<115 else np.nan
        scale=abs(y[12:n,c]-y[:n-12,c]).mean()
        rec=dict(origin=dates[n-1],h=h+1,category=C[c],pred=pred,y=a,n_cal=len(known))
        for level in (80,95):
            q=sorted(known)[int(np.ceil((len(known)+1)*level/100))-1]
            lo,hi=pred*np.exp([-q,q])
            rec.update({f'lo{level}':lo,f'hi{level}':hi,f'coverage{level}':lo<=a<=hi,
                        f'width{level}':hi-lo,f'IS{level}':(hi-lo+2*max(0,lo-a,a-hi)/(1-level/100))/scale})
        rows.append(rec)
r=pd.DataFrame(rows)
ev=r.iloc[:-15]
ev.to_csv(root/'interval_oof.csv',index=False)
for key in ['category','h']:
    ev.groupby(key)[['coverage80','width80','IS80','coverage95','width95','IS95']].mean().to_csv(root/f'interval_{key}.csv')
for i in [5,6]:
    path=next(root.glob(f'附件{i}*'))
    frame=pd.read_csv(path)
    for col in frame.columns[1:]:
        category,_,field=col.partition('_')
        frame[col]=r.iloc[-15:].query('category==@category')[field or 'pred'].values
    frame.to_csv(path,index=False,float_format='%.2f',encoding='utf-8-sig')

# Paired inference on origins. This does not remove post-selection bias.
loss=d.pivot_table(index='n',columns='model',values='MASE')
rng=np.random.default_rng(20261213)
idx=(rng.integers(0,51,(5000,11,1))+np.arange(5)).reshape(5000,-1)[:,:51]%51
pairs=[]
for key in loss:
    diff=(loss[key]-loss.media).values
    pairs.append([key,diff.mean(),(diff<0).sum(),*np.quantile(diff[idx].mean(1),[.025,.975])])
pd.DataFrame(pairs,columns=['model','delta','wins','low','high']).to_csv('paired4.csv',index=False)

# Joint Student-t residual paths with shrinkage across the 15 coordinates.
from scipy.stats import chi2
E=np.log(test.y.values/test.pred.values).reshape(51,15)
draws=rng.standard_normal((10000,15))/np.sqrt(rng.chisquare(5,(10000,1))/5)
bands=[]
for i in range(23,52):
    train=E[:i-4] if i<51 else E
    q=np.maximum(.04,np.median(abs(train),axis=0)/.727)
    corr=np.corrcoef(np.clip(train/q,-3,3).T)
    samples=draws@np.linalg.cholesky(.65*corr+.35*np.eye(15)).T*q
    for level in [.8,.95]:
        radius=np.quantile((abs(samples)/q).max(1),level)*q
        bands.append([i,level,len(train),int((abs(E[i])<=radius).all()) if i<51 else None,np.mean(2*np.sinh(radius))])
    if i==51:
        sim=np.exp(samples+history[115][chosen].reshape(15))
        pd.DataFrame(sim,columns=[f'{k}_{m}' for m in range(8,13) for k in C]).to_csv('paths4.csv',index=False)
pd.DataFrame(bands,columns=['index','level','n','hit','relative_width']).to_csv('probability4.csv',index=False)
