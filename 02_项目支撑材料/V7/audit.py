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
print('Audit passed')

# Compare with the frozen pre-change V7 outputs, without using forecast truths as features.
frozen = root/'config'
before = pd.read_csv(frozen/'policies.csv').set_index('plan')
changes = []
for r in policies.itertuples():
    if r.plan=='V5':
        continue
    for metric in ['mean','tail','floor']:
        earlier = before.loc[r.plan,metric]
        after = getattr(r,metric)
        assert after>=earlier-1e-6
        changes.append([r.plan,metric,earlier,after])
    def reverse(folder):
        return pd.read_csv(folder/'adverse.csv').query("response=='reverse' and plan==@r.plan").set_index('lag')
    for metric in ['mean','minimum','floor']:
        prior,new = reverse(frozen)[metric],reverse(out)[metric]
        assert (new>=prior-1e-6).all()
        if metric=='floor':
            assert new.min()>=.96-1e-7
        changes.append([r.plan,'reverse_'+metric,prior.min(),new.min()])
save(changes,'plan metric before after','regression')
old_scores = pd.read_csv(frozen/'scores.csv').query("model=='V6'")
np.testing.assert_allclose(old_scores[['MASE','sMAPE']],scores.query("model=='V7'")[['MASE','sMAPE']])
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
pd.testing.assert_frame_equal(chosen,pd.read_csv(frozen/'benchmark.csv'))
print('Regression checks passed')
# Verify tie plans independently under the same guards and risk weights.
boundaries=pd.read_csv(out/'costs.csv').query("objective=='balanced'")
g0,_=validate(chosen[X].values)
utility=lambda g:.35*g.mean()+.65*tailcut(g)@g
for r in boundaries.itertuples():
    if not np.isfinite(r.upper):
        continue
    alt=pd.read_csv(out/('tie_'+r.resource+'.csv'))[X].values
    check_plan(alt)
    ix=np.array([float(alt[h,j]==v) for h,j,v in levels])
    np.testing.assert_allclose(values@ix,alt)
    guards,minimum=prior_limits('balanced')
    for con in guards:
        delta=con.A@np.r_[ix,0]
        assert (delta>=con.lb-1e-5).all() and (delta<=con.ub+1e-5).all()
    g,_=validate(alt)
    assert tailcut(g)@g>=minimum-1e-5
    saving=chosen[r.resource].sum()-alt[:,X.index(r.resource)].sum()
    assert saving>0
    np.testing.assert_allclose(utility(g0)-utility(g),saving*r.upper,atol=1e-5)
print('Cost, format and baseline checks passed')
for q in [.8,.95]:
    metrics=cov[cov.q==q].groupby('method').mean(numeric_only=True)
    for col in ['joint','marginal']:
        assert metrics.loc['marginal',col]>=metrics.loc['original',col]
    for col in ['width','relative_width','winkler']:
        assert metrics.loc['marginal',col]<=metrics.loc['original',col]
