"""Stress tests hold the baseline and allocation fixed. No tuning on outcomes."""
from core import *
ref=hist[103:108]
r=pd.read_csv(old/'response/response.csv')
beta=np.array([r[r.spec==s].pivot(index='input',columns='category',values='estimate').loc[X,C].values for s in ['current','lag1']])
anchor=np.median([hist[-k:-k+5] for k in [12,24,36]],axis=0)
base=pred[-1]*np.exp(np.log(ref/anchor)@beta[0])
w=base.copy()
w[1]*=1-np.array([.8,.4,.5])/52
doc=pd.read_csv(out/'monthly.csv')
rows=[]
for plan,d in doc.groupby('plan'):
    z=d[['new_'+key for key in X]].values
    assert (z>=hist.min(0)).all() and (z<=hist.max(0)).all()
    for j in [0,3]:assert z[:,j].sum()<=ref[:,j].sum()+1e-7
    for mode in ['original','half','zero','reverse','ramp','mail_cap']:
        a=z.copy()
        b=beta*dict(half=.5,zero=0,reverse=-1).get(mode,1)
        if mode=='ramp':
            for t in range(5):
                prev=hist[-1] if t==0 else a[t-1]
                for j in [2,4]:a[t,j]=min(a[t,j],np.floor(prev[j]*1.10))
        if mode=='mail_cap':a[1,0]=min(a[1,0],ref[1,0]*2)
        effects=[]
        for lag,be in enumerate(b):
            effect=np.expm1(np.log(a/ref)[:,:,None]*be).sum(1)
            effects.append(np.pad((w[lag:]*effect[:5-lag]).sum(1)*5/6,(lag,0)))
        m=np.mean(effects,axis=0)
        if mode=='original':np.testing.assert_allclose(m,d.gain,atol=1e-6)
        rows.append([plan,mode,*np.sum(effects,axis=1),m.sum(),m.min(),*m])
pd.DataFrame(rows,columns='plan mode now lag mean worst_month aug sep oct nov dec'.split()).to_csv(out/'stress_v10.csv',index=False)
x=pd.read_csv(out/'final_oof.csv')
a=pd.read_csv(src/'prefix4.csv')
a=a[a.n.between(60,110)]
v7=x.copy()
v7['pred']=[np.load(old/'forecast.npy')[i-36,j-1,C.index(c)] for i,j,c in zip(x.n,x.h,x.category)]
v7['sMAPE']=sm(v7.actual,v7.pred)
v7['MASE']=[abs(r.actual-r.pred)/abs(sales[12:r.n,C.index(r.category)]-sales[:r.n-12,C.index(r.category)]).mean() for r in v7.itertuples()]
test=[]
for key in ['specialist','media','kalman0.01','xgb','lgb','hierarchy','V7','V10']:
    d=x if key=='V10' else v7 if key=='V7' else a[a.model==key]
    assert len(d)==765
    sep=(d.n+d.h-1)%12==8
    for label,z in [('all',d),('July',d[d.n%12==7]),('Sep',d[sep]),('other',d[~sep]),('disjoint',d[d.n%5==0])]+[(f'h{i}',d[d.h==i]) for i in range(1,6)]:
        test.append([key,label,len(z),z.MASE.mean(),z.sMAPE.mean()])
pd.DataFrame(test,columns='model sample count MASE sMAPE'.split()).to_csv(out/'scores_v10.csv',index=False)
for row in x.itertuples():
    c=C.index(row.category)
    target=sales[row.n+row.h-1,c]
    scale=abs(sales[12:row.n,c]-sales[:row.n-12,c]).mean()
    np.testing.assert_allclose([target,sm(target,row.pred),abs(target-row.pred)/scale],[row.actual,row.sMAPE,row.MASE],atol=1e-8)
print('765 records independently checked')

