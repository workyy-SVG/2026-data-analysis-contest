import hashlib
import sys
import pandas as pd
import numpy as np
from forecast import out,src,C,X,sales,events,actual,cube,N

files = [next(out.glob(f'附件{i}*')) for i in (5,6,7)]
frames = [pd.read_csv(f) for f in files]
for f,t in zip(files,frames):
    template = pd.read_csv(src/'submission'/f.name)
    assert t.columns.equals(template.columns) and t.DATE_.equals(template.DATE_)
    assert np.isfinite(t.values[:,1:].astype(float)).all()
point,bands,plan = frames
for c in C:
    v = np.stack([bands[c+'_lo95'],bands[c+'_lo80'],point[c],bands[c+'_hi80'],bands[c+'_hi95']])
    assert (v>0).all() and (np.diff(v,axis=0)>=0).all()
for c in X:
    assert plan[c].between(events[c].min(),events[c].max(),inclusive='neither').all()
    if c!='print':
        assert (plan[c]%1==0).all()
for c in ['mail','print']:
    assert plan[c].sum()<=pd.read_csv(src/'allocation/reference.csv')[c].sum()+1e-7
assert (plan.phone/plan.service).max()<=(events.phone/events.service).max()
w = pd.read_csv(out/'weights.csv',index_col=0).values.reshape(-1,6,3)
np.testing.assert_allclose(w.sum(1),1)
assert (w>0).all()
o = (N>=60)&(N<=110)
r = np.load(out/'paths.npy')
def loss(r):
    return (200*abs(r-1)/(r+1)).mean((1,2))
rng = np.random.default_rng(41)
idx = ((rng.integers(0,51,(5000,11,1))+np.arange(5))%51).reshape(5000,-1)[:,:51]
for name in ['rolling','specialist']:
    diff = loss(r)-loss(actual[o]/cube(name)[o])
    print(name,diff.mean(),np.quantile(diff[idx].mean(1),[.025,.975]))
manifest = ''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files+[out/'bands.csv'])
lock = out/"V5.sha256"
if not lock.exists() and len(sys.argv)==1:
    lock.write_text(manifest)
assert manifest==lock.read_text()
if len(sys.argv)>1:
    truth = pd.read_csv(sys.argv[1])
    assert truth.columns.equals(point.columns) and truth.DATE_.equals(point.DATE_)
    y = truth[C].values
    assert np.isfinite(y).all() and (y>=0).all()
    print('sMAPE',loss((y/point[C].values)[None])[0],'MASE',
          (abs(y-point[C].values)/abs(sales[12:]-sales[:-12]).mean(0)).mean())
    for key,t in pd.read_csv(out/'bands.csv').groupby(['type','q']):
        assert list(zip(t.h,t.category))==[(i,c) for i in range(1,6) for c in C]
        hit = (y.ravel()>=t.lo)&(y.ravel()<=t.hi)
        print(key,hit.mean(),hit.all())
print('OK')
grid = pd.read_csv(out/'grid.csv',index_col=0)
best = grid[grid.eligible].sort_values(['worst','phone_total'],ascending=[False,True]).iloc[0]
assert best.floor>=.96 and best.margin>=.01
for k in X:
    np.testing.assert_allclose(plan[k],[best[f'{k}_{m}'] for m in range(8,13)])
mix = pd.read_csv(out/'selection.csv',index_col=0).values.reshape(-1,3,3)
np.testing.assert_allclose(mix.sum(1),1)
