from optimize import *
import json
for num in [5,6,7]:
    df = pd.read_csv(next(out.glob(f'附件{num}*')))
    assert df.DATE_.equals(dates.DATE_)
    assert df.columns.equals(pd.read_csv(next(src.glob(f'附件{num}*'))).columns)
    assert np.isfinite(df.iloc[:,1:].values).all()
point,band,chosen = [pd.read_csv(next(out.glob(f'附件{n}*'))) for n in [5,6,7]]
for c in C:
    ordered = np.array([band[c+'_lo95'],band[c+'_lo80'],point[c],band[c+'_hi80'],band[c+'_hi95']])
    assert (ordered>0).all() and (np.diff(ordered,axis=0)>=0).all()
assert chosen.equals(pd.read_csv(out/'balanced.csv'))
np.testing.assert_allclose(point[C],pred[-1].round(2))
sel = pd.read_csv(out/'selection.csv')
assert (sel.completed==(sel.n-40).clip(lower=0)).all()
assert sel[pool].min().min()>-1e-7
np.testing.assert_allclose(sel[pool].sum(axis=1),1)
cov = pd.read_csv(out/'coverage.csv')
assert (cov.m==cov.n-64).all()
assert (cov.groupby(['method','q']).size()==28).all()
scores = pd.read_csv(out/'scores.csv')
np.testing.assert_allclose(sm(actual[o],pred[o]).mean(),scores.query("model=='V7' and slice=='all'").sMAPE.item())
s = []
for i,h,j in np.ndindex(len(N),5,3):
    if o[i] and (months[i,h]==9 or j==2):
        s.append([N[i],1989+(N[i]+h)//12,months[i,h],h+1,C[j],actual[i,h,j],pred[i,h,j],sm(actual[i,h,j],pred[i,h,j])])
save(s,'n year month h category actual forecast sMAPE','events_review')
policies = pd.read_csv(out/'policies.csv')
rows = []
extra = []
for r in policies.itertuples():
    plan = old if r.plan=='V5' else pd.read_csv(out/(r.plan+'.csv'))[X].values
    check_plan(plan)
    gains,floor = validate(plan)
    np.testing.assert_allclose([gains.mean(),tailcut(gains)@gains,floor],[r.mean,r.tail,r.floor])
    assert floor>=.96-1e-7
    if r.plan!='V5':
        for h,j in np.ndindex(5,5):
            assert (h,j,plan[h,j]) in levels
        objective = (1-r.risk)*r.mean+r.risk*r.tail
        np.testing.assert_allclose(objective,r.incumbent)
        assert -1e-7<=r.bound-objective<=.001*abs(objective)
    for j,c in enumerate(X):
        rows.append([r.plan,c,plan[:,j].sum(),limits[j],limits[j]-plan[:,j].sum()])
    # Complete response failure, joint adverse coefficient shifts and reversed effects.
    for label,coefs in [('zero',np.zeros_like(beta)),('half',np.array(beta)/2),('reverse',-np.array(beta))]:
        for lag,b in enumerate(coefs):
            impact = np.expm1(np.log(plan/ref)[:,:,None]*b).sum(1)[:5-lag]
            change = (paths[:,lag:]*impact).sum((1,2))
            rows2 = [r.plan,label,lag,change.mean(),change.min(),(1+(base[lag:]*impact).sum(1)/base[lag:].sum(1)).min()]
            if label=='zero':
                assert (change==0).all()
            extra.append(rows2)
save(rows,'plan resource used cap slack','slack')
save(extra,'plan response lag mean minimum floor','adverse')

# Compare policies under identical recomputed forecasts and residual paths.
frozen=root/'config'
changes=[]
for r in policies.itertuples():
    if r.plan=='V5':continue
    prior=pd.read_csv(frozen/(r.plan+'.csv'))[X].values
    g,f=validate(prior)
    for metric,v in zip(['mean','tail','floor'],[g.mean(),tailcut(g)@g,f]):
        now=getattr(r,metric)
        assert now>=v-1e-6,(r.plan,metric,now,v)
        changes.append([r.plan,metric,v,now])
    for lag,b in enumerate(beta):
        impact=np.expm1(np.log(prior/ref)[:,:,None]*-b).sum(1)[:5-lag]
        change=(paths[:,lag:]*impact).sum((1,2))
        row=next(t for t in extra if t[:3]==[r.plan,'reverse',lag])
        assert row[3]>=change.mean()-1e-6 and row[4]>=change.min()-1e-6 and row[5]>=.96-1e-7,row
save(changes,'plan metric before after','regression')
import re,csv
for _,t in pd.read_csv(out/'joint_candidate.csv').groupby('q'):
    assert len(t)==15 and (t.lo>0).all()
    assert (t.lo.values<=point[C].values.ravel()).all() and (t.hi.values>=point[C].values.ravel()).all()
for k in [5,6,7]:
    with next(out.glob(f'附件{k}*')).open(encoding='utf-8-sig') as f:
        records=list(csv.reader(f))[1:]
    assert len(records)==5
    for rec in records:
        for i,v in enumerate(rec[1:]):
            assert re.fullmatch(r'\d+\.\d{2}' if k!=7 or i==3 else r'\d+',v),v
for q in [.8,.95]:
    metrics=cov[cov.q==q].groupby('method').mean(numeric_only=True)
    for col in ['joint','marginal']:
        assert metrics.loc['marginal',col]>=metrics.loc['original',col]
    for col in ['width','relative_width','winkler']:
        assert metrics.loc['marginal',col]<=metrics.loc['original',col]

print('same-scenario audit passed')
