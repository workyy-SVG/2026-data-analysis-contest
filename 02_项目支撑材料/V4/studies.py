"""独立于正式预测的稳健性实验。"""
import numpy as np
import pandas as pd
from pathlib import Path

def read(n):
    return pd.read_csv(n+'.csv')
def write(n,rows,keys):
    pd.DataFrame(rows,columns=keys.split()).to_csv(n+'.csv',index=False)
C=['men','women','jewel']
X=['mail','page','phone','print','service']
e=read('events')
y=e.pivot(index='origin',columns='category',values='sales')[C]
# 仅使用历史训练数据拟合趋势和月度虚拟变量，迭代稳健降权
def huber(a,h=5):
    n=len(a)
    x=np.arange(n+h)
    d=np.column_stack((np.eye(12)[x%12],x/12))
    m=d[:n]
    res=[]
    for v in np.log(a).T:
        w=np.ones(n)
        for _ in range(12):
            coef=np.linalg.lstsq(m*w[:,None],v*w,rcond=None)[0]
            r=v-m@coef
            scale=max(1e-6,1.4826*np.median(abs(r-np.median(r))))
            w=np.minimum(1,1.35*scale/np.maximum(abs(r),1e-8))**.5
        res.append(np.exp(d[n:]@coef))
    return np.stack(res,axis=1)

f=read('forecast/selected_oof')
rows=[]
for origin,t in f.groupby('origin'):
    past=y.loc[:origin].values
    scale=abs(past[12:]-past[:-12]).mean(0)
    actual=t.pivot(index='h',columns='category',values='y')[C].values
    media=t.pivot(index='h',columns='category',values='pred')[C].values
    robust=huber(past)
    for method,p in [('specialist',media),('Huber',robust),('blend25',.75*media+.25*robust)]:
        for i,j in np.ndindex(5,3):
            a,b=actual[i,j],p[i,j]
            rows.append([origin,i+1,C[j],method,a,b,abs(a-b)/scale[j],200*abs(a-b)/(a+b)])
write('robust_study',rows,'origin h category model y pred MASE sMAPE')
# 以完整五个月为单位重采样，避免跨品类打散误差。
r=read('forecast/interval_oof')
r['err']=np.log(r.y/r.pred)
cols=pd.MultiIndex.from_product([range(1,6),C])
def paths(field):
    return r.pivot(index='origin',columns=['h','category'],values=field)[cols]
err=paths('err')
rng=np.random.default_rng(20261213)
rows=[]
for i in range(23,len(err)):
    past=err.values[:i-4]
    o=err.index[i]
    a=paths('y').values[i]
    p=paths('pred').values[i]
    boot=past[rng.integers(0,len(past),size=3000)]
    for level in [80,95]:
        alpha=1-level/100
        q=np.sort(abs(past),axis=0)[int(np.ceil((len(past)+1)*level/100))-1]
        bounds={'V4':(paths('lo'+str(level)).values[i],paths('hi'+str(level)).values[i]),
                'whole':(p*np.exp(-q),p*np.exp(q)),
                'bootstrap':p*np.exp(np.quantile(boot,[alpha/2,1-alpha/2],axis=0))}
        for k,(lo,hi) in bounds.items():
            hit=(a>=lo)&(a<=hi)
            score=(hi-lo+2/alpha*np.maximum(0,np.maximum(lo-a,a-hi)))/p
            rows.append([o,k,level,hit.mean(),hit.all(),((hi-lo)/p).mean(),score.mean()])
write('interval_study',rows,'origin method level coverage joint width score')
# 情景销售推演，保留计划原貌。分别改变 9 月投放并将压力施加到实际配置。
plans=read('plans')
base=plans.query("policy=='base'")[X].values
B=pd.read_json('allocation/summary.json',typ='series').base_by_category
B=np.array(B)
coefs=read('response/response')
rows=[]
for spec,lag in [('current',0),('lag1',1)]:
    beta=coefs[coefs.spec==spec].pivot(index='input',columns='category',values='estimate').loc[X,C].values
    for k in ['base','robust','F95','F100']:
        plan=plans[plans.policy==k][X].values
        for mode,mail,ad in [('normal',1,1),('mild',.9,1),('deep',.6,1),('joint',.6,.75),('historical',0,1)]:
            x=plan.copy()
            x[1,0]=1147 if mode=='historical' else round(x[1,0]*mail)
            x[1,3]*=ad
            ratio=np.log(x/base)[:5-lag]
            z=B.copy()
            z[lag:]*=1+np.expm1(ratio[:,:,None]*beta).sum(1)
            rows.append([spec,k,mode,x[1,0],x[1,3],z.sum(),(z.sum(1)/B.sum(1)).min(),z.sum(1)[1+lag]])
write('stress',rows,'spec policy scenario mail print sales min_ratio affected_month_sales')
# 留一年弹性敏感性，基准不变
rows=[]
for (year,j),d in read('response/year_out').groupby(['year','lag']):
    beta=d.pivot(index='input',columns='category',values='beta').loc[X,C].values
    for k in ['nominal','robust','F95','F100']:
        ratio=np.log(plans[plans.policy==k][X].values/base)[:5-j]
        delta=(B[j:]*np.expm1(ratio[:,:,None]*beta).sum(1)).sum()
        rows.append([year,j,k,delta])
write('policy_jackknife',rows,'year lag policy gain')
