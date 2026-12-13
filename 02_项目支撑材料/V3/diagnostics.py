from pathlib import Path
import pandas as pd,numpy as np
X=['mail','page','phone','print','service']
def dd(frame,spec):
 return frame[frame.spec==spec].pivot(index='input',columns='category',values='estimate').loc[X,['men','women','jewel']].to_numpy()
root=Path(__file__).resolve().parent
o=pd.read_csv(root/'forecast/all_oof.csv')
t=pd.read_csv(root/'forecast/interval_oof.csv')
t.groupby('origin')[['coverage80','coverage95']].all().to_csv(root/'joint.csv')
print(t.groupby('origin')[['coverage80','coverage95']].all().sum())
s=o.assign(z=np.log(o.pred)).groupby(['category','origin','h']).z
print(s.count().value_counts())
b=pd.read_csv(root/'allocation/reference.csv')[X].values
a=pd.read_json(root/'allocation/summary.json',typ='series')
B=np.array(a.base_by_category)
beta=dd(pd.read_csv(root/'response/response.csv'),'current')
shift=np.log(b/np.array(a.anchors))@beta
res=[]
for i,c in enumerate(['men','women','jewel']):
 r=t[t.category==c]
 u=abs(np.log(r.y/r.pred))
 res.append([c,1.4826*np.median(abs(u-u.median())),s.std()[c].mean(),shift[:,i].std(ddof=1),shift[1,i]])
df=pd.DataFrame(res,columns=['category','MAD_abs','mean_sd','sd_shift','sep_shift'])
print(df)
df.to_csv(root/'spread.csv',index=False)
x=pd.read_csv(next(root.glob('附件7*.csv')))[X].values
def calc(x):
 return B.sum(1)+(B[:,None,:]*np.expm1(np.log(x/b)[:,:,None]*beta)).sum((1,2))
for i in (0,1):
 while calc(x)[i]<.95*B[i].sum():
  x[i,0]+=1
  x[3,0]-=1
assert (calc(x)>=.95*B.sum(1)).all() and x[:,0].sum()==49838
print(x[:,0],calc(x),calc(x).sum()-B.sum())
pd.DataFrame(dict(mail=x[:,0],sales=calc(x),ratio=calc(x)/B.sum(1))).to_csv(root/'floor95.csv',index=False)
print(shift)
rate=t.assign(e=t.y/t.pred).pivot(index='origin',columns=['h','category'],values='e').reindex(columns=pd.MultiIndex.from_product([range(1,6),['men','women','jewel']])).values.reshape(-1,5,3)
sc=B*rate/rate.mean(0)
lag=dd(pd.read_csv(root/'response/response.csv'),'lag1')
rows=[]
for plan in [pd.read_csv(next(root.glob('附件7*.csv')))[X].values,x]:
 for j,coef in enumerate([beta,lag]):
  g=(sc[:,j:,None,:]*np.expm1(np.log(plan/b)[:5-j,:,None]*coef)).sum((1,2,3))
  rows.append(['floor95' if plan is x else 'robust',j,g.mean(),np.sort(g)[:6].mean()])
  print(g.mean(),np.sort(g)[:6].mean())
pd.DataFrame(shift,columns=['men','women','jewel']).to_csv(root/'shift.csv',index=False)

pd.DataFrame(rows,columns=['plan','lag','mean','tail']).to_csv(root/'risk95.csv',index=False)
