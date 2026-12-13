from forecast import C,X,events,out,src,sales
import numpy as np
import pandas as pd
from itertools import product

hist = events[events.category=='men'].sort_values('origin')[X].values
refdoc = pd.read_csv(src/'allocation/reference.csv')
ref = refdoc[X].values.astype(float)
old = pd.read_csv(next((src/'submission').glob('附件7*')))[X].values
assert np.array_equal(ref,hist[-12:-7])
# Log year-on-year changes, lagged controls and future exposure placebo.
def regress(y,x):
    inv = np.linalg.pinv(x.T@x)
    b = inv@x.T@y
    z = x*(y-x@b)[:,None]
    meat = z.T@z
    for lag in range(1,13):
        cross = z[lag:].T@z[:-lag]
        meat += (1-lag/13)*(cross+cross.T)
    se = np.sqrt(np.diag(inv@meat@inv)*len(x)/(len(x)-len(b)))
    return b,se

dx = np.log(hist[12:]/hist[:-12])
rows = []
for c,y in zip(C,sales.T):
    dy = np.log(y[12:]/y[:-12])
    controls = np.column_stack([np.ones(len(dx)-2),np.arange(len(dx)-2),dy[:-2],dx[:-2]])
    for label,inputs in [('current',dx[1:-1]),('lead',dx[2:])]:
        x = np.column_stack([controls,inputs] if label=='current' else [controls,dx[1:-1],inputs])
        b,se = regress(dy[1:-1],x)
        for key,v,s in zip(X,b[-5:],se[-5:]):
            rows.append([c,key,label,v,v-1.96*s,v+1.96*s,abs(v)>1.96*s])
pd.DataFrame(rows,columns=['category','input','test','estimate','lo','hi','flag']).to_csv(out/'placebo.csv',index=False)
resp = pd.read_csv(src/'response/response.csv')
def coef(spec):
    return resp[resp.spec==spec].pivot(index='input',columns='category',values='estimate').loc[X,C].values
b0,b1 = coef('current'),coef('lag1')
point = pd.read_csv(next(out.glob('附件5*')))[C].values
anchor = np.median([hist[-12*k:-12*k+5] for k in (1,2,3)],axis=0)
baseline = point*np.exp(np.log(ref/anchor)@b0)
paths = np.load(out/'paths.npy')
paths = baseline*paths/paths.mean(0)
lo,hi = hist.min(0),hist.max(0)
cap = (hist[:,2]/hist[:,4]).max()
plans = [ref,old]
for move,ad,staff in product(np.arange(21)/20,np.arange(21)/20,range(6)):
    x = ref.copy()
    x[:,0] = ref[:,0]+np.rint(move*(old[:,0]-ref[:,0]))
    x[:,3] = np.round(ref[:,3]+ad*(old[:,3]-ref[:,3]),2)
    x[0,0] += ref[:,0].sum()-x[:,0].sum()
    x[0,3] = round(x[0,3]+ref[:,3].sum()-x[:,3].sum(),2)
    x[:,2] = np.minimum(56,ref[:,2]+staff)
    x[:,4] = np.minimum(60,x[:,4])
    plans.append(x)
x = np.array(plans)
table = pd.DataFrame({'edges':((x<=lo)|(x>=hi)).sum((1,2)),
                      'capacity':(x[:,:,2]/x[:,:,4]).max(1),
                      'phone_total':x[:,:,2].sum(1)})
table["margin"] = np.minimum((x-lo)/(hi-lo),(hi-x)/(hi-lo)).min((1,2))
valid = (table.margin>=.01)&(table.capacity<=cap)&(x.sum(1)[:,[0,3]]<=ref.sum(0)[[0,3]]+1e-7).all(1)
# Evaluate loss of each individual channel response as well as timing uncertainty.
for j,b in enumerate([b0,b1]):
    for k in ['full','null']+X:
        a = b.copy()
        if k=='null':
            a[:] = 0
        elif k!='full':
            a[X.index(k)] = 0
        impact = np.expm1(np.log(x/ref)[:,:5-j,:,None]*a).sum(2)
        delta = np.einsum('ijk,ljk->il',impact,paths[:,j:])
        floor = (1+(impact*baseline[j:]).sum(2)/baseline[j:].sum(1)).min(1)
        table[f'floor{j}_{k}'] = floor
        table[f'gain{j}_{k}'] = delta.mean(1)
        table[f'tail{j}_{k}'] = np.sort(delta)[:,:6].mean(1)
        valid &= floor>=.96-1e-9
        shock = baseline.copy()
        shock[1] *= [0.2,0.6,0.5]
        table[f"shock{j}_{k}"] = (impact*shock[j:]).sum((1,2))
table["eligible"] = valid
table['worst'] = table.filter(regex='^(tail|shock)[01]_(?!null)').min(axis=1)
table["floor"] = table.filter(regex="^floor").min(axis=1)
for month in range(5):
    for j,key in enumerate(X):
        table[f"{key}_{month+8}"] = x[:,month,j]
table.to_csv(out/'grid.csv')
print(valid.sum(),table.filter(regex='floor').min(axis=1)[2:].max())
best = table[valid].sort_values(['worst','phone_total'],ascending=[False,True]).index[0]
print(best,x[best])
table.loc[[0,1,best]].to_csv(out/'comparison.csv')
refdoc[X] = x[best]
for col in ['mail','phone','page','service']:
    refdoc[col] = refdoc[col].astype(int)
refdoc.to_csv(out/'附件7_配置方案.csv',index=False,encoding='utf-8-sig')
