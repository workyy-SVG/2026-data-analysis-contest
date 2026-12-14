"""Fixed exploratory calendar blend. Only past completed paths enter calibration."""
from common import *
import subprocess,sys
baseline=root/'baseline'
out.rename(baseline)
out.mkdir()
baseline.rename(out/'V7')
old=out/'V7'
p=np.load(old/'forecast.npy')
season=months==9
expert=np.stack([cube(m)[:,:,j] for j,m in enumerate(['xgb','anchored','staff'])],axis=2)
expert[season]=cube('media')[season]
def metrics(q):
    e=sm(actual[o],q[o])
    scale=np.array([abs(sales[12:n]-sales[:n-12]).mean(0) for n in N[o]])
    return [e.mean(),(abs(actual[o]-q[o])/scale[:,None]).mean(),e[-15:].mean(),
            e[season[o]].mean(),e[~season[o]].mean(),*e.mean((0,1)),*e.mean((0,2))]
q=np.sqrt(p*expert)
table=pd.DataFrame([metrics(p),metrics(q)],index=['V7','V8'],
 columns='sMAPE MASE recent September other men women jewel h1 h2 h3 h4 h5'.split())
print(table.T)
table.to_csv(out/'comparison.csv')
# Keep slice regressions visible. A benchmark is not an invariant for every subgroup.
assert np.isfinite(table.values).all() and (table.values>=0).all()
assert (table.loc['V8',['sMAPE','MASE']]<=table.loc['V7',['sMAPE','MASE']]).all()
table.T.assign(delta=table.loc['V8']-table.loc['V7']).to_csv(out/'slice_deltas.csv')
np.save(out/'forecast.npy',q)
doc=dates.copy()
doc[C]=q[-1].round(2)
submit(5,doc)
rows=[]
for k in range(68,105,12):
    ix=N[o,None]+np.arange(5)==k
    for j,c in enumerate(C):
        rows.append([1989+k//12,c,hist[k,0],sales[k,j],*[sm(actual[o],a[o])[ix][:,j].mean() for a in (p,q)]])
save(rows,'year category observed_mail actual V7 V8','september')
# Replay historical downside by event, collapsing repeated forecasts for a given month.
ratios=np.array([np.median((actual[o]/q[o])[N[o,None]+np.arange(5)==k],0) for k in range(68,105,12)])
save([[year,*q[-1,1]*np.minimum(r,1)] for year,r in enumerate(ratios,1994)],'event men women jewel','downside')
subprocess.run([sys.executable,'risk.py'],check=True)
for folder in [old,out]:
    z=pd.read_csv(folder/'coverage.csv')
    print(z.query("method in ['marginal','joint']").groupby(['method','q'])[['joint','marginal','relative_width','winkler']].mean())
# Preserve V7 80% bounds including the exact archived calibration rows.
for filename in ['bands','coverage']:
    def load(folder):
        return pd.read_csv(folder/(filename+'.csv'))
    current=load(out)
    keep=(current.method=='marginal')&(current.q==.8)
    before=load(old)
    assert before[keep].iloc[:,:4].equals(current[keep].iloc[:,:4])
    current.to_csv(out/(filename+'_trial.csv'),index=False)
    current.loc[keep]=before.loc[keep]
    current.to_csv(out/(filename+'.csv'),index=False)
def intervals(folder):
    return pd.read_csv(next(folder.glob('附件6*')))
doc=intervals(out)
cols=doc.filter(regex='80$').columns
doc[cols]=intervals(old)[cols]
for c in C:
    assert (np.diff(doc[[c+'_lo95',c+'_lo80',c+'_hi80',c+'_hi95']],axis=1)>=0).all()
    assert doc[c+'_lo80'].gt(0).all()
    assert pd.Series(q[-1,:,C.index(c)]).between(doc[c+'_lo80'],doc[c+'_hi80']).all()
submit(6,doc)
