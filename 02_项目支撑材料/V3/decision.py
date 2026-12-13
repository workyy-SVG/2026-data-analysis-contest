"""限制调拨策略下的有限枚举，金额以原始单位表示。"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from itertools import product

X=['mail','page','phone','print','service']
C=['men','women','jewel']
def file(name):
    return pd.read_csv(name+'.csv')
hist=pd.read_excel(next(Path(sys.argv[1]).glob('附件1*.xlsx')),sheet_name='MonthlyData').dropna()
base=file('allocation/reference')
ref=base[X].to_numpy(float)
rob=file('allocation/附件7_配置方案')[X].to_numpy(float)
b=np.array(json.loads(Path('allocation/summary.json').read_text(encoding='utf8'))['base_by_category'])
t=file('forecast/selected_oof')
r=t.assign(e=t.y/t.pred).pivot(index='origin',columns=['h','category'],values='e')
e=r.reindex(columns=pd.MultiIndex.from_product([range(1,6),C])).values.reshape(-1,5,3)
sc=b*e/e.mean(0)
def coeff(spec):
    return file('response/response').query('spec==@spec').pivot(index='input',columns='category',values='estimate').loc[X,C].values
beta,lag=map(coeff,['current','lag1'])
def valid(x):
    return ((x>=hist[X].min().values-1e-7).all() and (x<=hist[X].max().values+1e-7).all()
        and (x.sum(0)[[0,3]]<=ref.sum(0)[[0,3]]+1e-7).all()
        and (x[:,[0,1,2,4]]%1==0).all())
plans={'base':ref,'nominal':file('allocation/nominal')[X].values,'robust':rob,'floor95':rob.copy()}
plans['floor95'][:,0]=file('floor95').mail
cap=(hist.phone/hist.service).max()
for ad,limited,aug,sep,donor in product([0,.25,.5,.75,1],[0,1],range(0,1201,100),range(0,1501,100),[3,4]):
    x=rob.copy()
    x[:,3]=np.round(ref[:,3]+ad*(rob[:,3]-ref[:,3]),2)
    x[-1,3]=round(ref[:,3].sum()-x[:-1,3].sum(),2)
    if limited:
        x[:,2]=np.minimum(x[:,2],np.floor(cap*x[:,4]+1e-8))
    x[[0,1,donor],0]+=[aug,sep,-aug-sep]
    plans[f'p{len(plans)}']=x
lo,hi=hist[X].min().values,hist[X].max().values
p=pd.DataFrame(index=list(plans))
x=np.stack(list(plans.values()))
p['valid']=((x>=lo-1e-7)&(x<=hi+1e-7)).all((1,2))&(x.sum(1)[:,[0,3]]<=ref.sum(0)[[0,3]]+1e-7).all(1)
p['capacity']=(x[:,:,2]/x[:,:,4]).max(1)<=cap+1e-8
for j,coef in enumerate([beta,lag]):
    impact=np.expm1(np.log(x/ref)[:,:5-j,:,None]*coef).sum(2)
    delta=np.einsum('ijk,ljk->il',impact,sc[:,j:])
    p[f'mean{j}']=delta.mean(1)
    p[f'tail{j}']=np.sort(delta)[:,:6].mean(1)
    p[f'q10_{j}']=np.quantile(delta,.1,axis=1)
    sales=np.broadcast_to(b.sum(1),(len(x),5)).copy()
    sales[:,j:]+=(impact*b[j:]).sum(2)
    p[f'min{j}']=(sales/b.sum(1)).min(1)
    for k in range(5):
        p[f'm{j}_{k+8}']=sales[:,k]
p['worst']=p[['tail0','tail1']].min(axis=1)
p.index.name='id'
p.to_csv('grid.csv')
chosen={i:i for i in list(plans)[:4]}
for floor in [90,95,98,100]:
    sub=p[p.valid&p.capacity&(p.min0>=floor/100-1e-9)&(p.min1>=floor/100-1e-9)]
    chosen[f'F{floor}']=sub.sort_values(['worst','mean0'],ascending=False).index[0]
out=p.loc[list(chosen.values())].reset_index()
out.insert(0,'policy',list(chosen))
out.to_csv('policies.csv',index=False)
rows=[]
for policy,key in chosen.items():
    assert valid(plans[key])
    df=base.copy()
    df[X]=plans[key]
    df.insert(0,'policy',policy)
    rows.append(df)
pd.concat(rows).to_csv('plans.csv',index=False)
np.testing.assert_allclose(out.iloc[2][['mean0','tail0','mean1','tail1']].values.astype(float),
    file('allocation/risk').query('policy=="robust"')[['mean_lift','tailmean_lift']].values.flatten())
print(out[['policy','capacity','min0','min1','mean0','mean1','worst']])
baseline=Path("baseline")
baseline.mkdir()
dest=Path('submission')
dest.mkdir()
for i in [5,6]:
    src=next(Path('.').glob(f'附件{i}*'))
    (dest/src.name).write_bytes(src.read_bytes())
target=rows[list(chosen).index('F95')].drop(columns='policy')
for k in ['mail','phone','page','service']:
    target[k]=target[k].astype(int)
target.to_csv(dest/'附件7_配置方案.csv',index=False,encoding='utf-8-sig',float_format='%.2f')
for src in Path('.').glob('附件*.csv'):
    src.rename(baseline/src.name)
