"""V3 历史审计和逐起点评价。"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import norm

read = pd.read_csv
def save(d,name):
    d.to_csv(name+'.csv',index=False,encoding='utf-8-sig')

data=Path(sys.argv[1])
raw=pd.read_excel(next(data.glob('附件1*.xlsx')),sheet_name='MonthlyData')
cats=['men','women','jewel']
inputs=['mail','page','phone','print','service']
assert raw.shape[0]==120 and raw[cats+inputs].iloc[115:].isna().all().all()
hist=raw.iloc[:115][cats+inputs].astype(float)
assert np.isfinite(hist).all().all() and (hist>0).all().all()
hist.index=pd.date_range('1989-01',periods=115,freq='MS').strftime('%Y-%m')
# 同月同比、过去三年局部异常、全期四分位异常仅供事件说明
events=[]
for col,s in hist.items():
    v=np.log(s)
    win=v.shift().rolling(36,min_periods=12)
    mad=win.apply(lambda x:np.median(abs(x-np.median(x))),raw=True)
    z=(v-win.median())/(1.4826*mad.replace(0,np.nan))
    q1,q3=v.quantile([.25,.75])
    flags=(v<q1-1.5*(q3-q1))|(v>q3+1.5*(q3-q1))
    events.append(pd.DataFrame(dict(origin=s.index,field=col,value=s,yoy=s.pct_change(12),
        local_z=z,iqr=flags,grade=np.where(flags|(abs(z)>3)|(abs(v.diff(12))>np.log(2)),'C','A'))))
save(pd.concat(events),'quality')
panel=read('audit/model_panel.csv')
event=panel.merge(read('response/components.csv'),left_on=['origin','category'],right_on=['month','category'])
event=event.merge(read('audit/features.csv')[['origin','category','active_ids']],on=['origin','category'])
event['mail_yoy']=event.groupby('category').mail.pct_change(12)
event['sales_yoy']=event.groupby('category').sales.pct_change(12)
assert len(event)==345
save(event,'events')
save(event[event.origin.str.endswith('-09')],'september')
# 配对差异，Bartlett 长期方差及 Holm 校正
def tests(errors,name):
    rows=[]
    for col,d in errors.items():
        x=d.to_numpy()
        u=x-x.mean()
        variance=(u@u+2*sum((1-k/6)*(u[k:]@u[:-k]) for k in range(1,6)))/len(x)**2
        p=2*norm.sf(abs(x.mean())/np.sqrt(variance)) if variance>1e-22 else 1
        rows.append([col,x.mean(),p,(x<0).sum()])
    t=pd.DataFrame(rows,columns=['model','delta','p','wins']).sort_values('p')
    t['holm']=np.minimum(1,(t.p*np.arange(len(t),0,-1)).cummax())
    save(t,name)
ab=read('audit/ablation_predictions.csv')
a=ab.pivot_table(index='origin',columns='model',values='MASE')
tests(a.drop(columns='base').sub(a.base,axis=0),'sources')
ab['target_month']=(ab.origin.str[-2:].astype(int)+ab.h-1)%12+1
save(ab.groupby(['model','target_month'],as_index=False)[['MASE','sMAPE']].mean(),'source_month')
# 逐月选择，历史不足时固定等权。每条内层误差必须完整结算。
o=read('forecast/all_oof.csv')
models=['equal','media','ad_only','damp','seasonal_naive','joint_var','own_ar','forest','holt_winters','robust_trend','direct_ridge','two_stage']
keys=['origin','target','category','h','y']
wide=o[o.model.isin(models)].pivot(index=keys,columns='model',values='pred')[models].reset_index()
assert len(wide)==765 and wide.notna().all().all()
loss=o.pivot_table(index='origin',columns='model',values='MASE')[models]
save(loss.corr().reset_index(),'correlation')
choices=[]
for i,origin in enumerate(loss.index):
    past=loss.iloc[:max(i-4,0)]
    if len(past):
        assert pd.Period(past.index[-1],freq='M')+5<=pd.Period(origin,freq='M')
    for window in [0,12]:
        train=past.tail(window) if window else past
        score=train.mean()
        best=score.idxmin() if len(train)>=6 else 'equal'
        weights=1/(score+1e-8) if len(train)>=6 else pd.Series({'equal':1.})
        sub=wide.origin==origin
        wide.loc[sub,f'pick{window}']=wide.loc[sub,best]
        wide.loc[sub,f'blend{window}']=wide.loc[sub,weights.index]@(weights/weights.sum())
        choices.append([origin,window,len(train),train.index[-1] if len(train) else '',best])
save(pd.DataFrame(choices,columns=['origin','window','n','last','winner']),'choices')
wide['pair']=(wide.media+wide.ad_only)/2
v=wide.melt(id_vars=keys,var_name='model',value_name='pred')
scales=hist[cats].diff(12).abs().expanding().mean().stack()
v['MASE']=abs(v.y-v.pred)/scales.reindex(pd.MultiIndex.from_frame(v[['origin','category']])).values
v['sMAPE']=200*abs(v.y-v.pred)/(v.y+v.pred)
save(v,'nested')
m=v.pivot_table(index='origin',columns='model',values='MASE')
tests(m.drop(columns='media').sub(m.media,axis=0),'paired')
groups={'all':v,'last15':v[v.origin>='1996-12'],'July':v[v.origin.str.endswith('-07')],
        'stride5':v[v.origin.isin(m.index[::5])],'September':v[v.target.str.endswith('-09')]}
rows=[]
for label,g in groups.items():
    for model,t in g.groupby('model'):
        e=t.groupby('origin').MASE.mean()
        rows.append([label,model,len(e),e.mean(),t.sMAPE.mean(),e.std(),e.median(),e.quantile(.9),e.max()])
save(pd.DataFrame(rows,columns='sample model n MASE sMAPE sd median q90 worst'.split()),'validation')
save(v.groupby(['model','category','h'],as_index=False)[['MASE','sMAPE']].mean(),'horizon')
# 单点和整条路径校准。联合带只用已经完全实现的起点。
interval=read('forecast/interval_oof.csv')
save(interval.groupby(['category','h'],as_index=False)[['coverage80','coverage95','width80','width95','IS80','IS95']].mean(),'calibration_v3')
r=interval.assign(err=abs(np.log(interval.y/interval.pred)))
paths=r.pivot(index='origin',columns=['h','category'],values='err')
bands=[]
for i in range(23,len(paths)+1):
    past=paths.iloc[:i-4] if i<len(paths) else paths
    scale=past.median().clip(lower=.001)
    for p in [.8,.95]:
        score=(past/scale).max(axis=1).sort_values()
        q=score.iloc[int(np.ceil((len(score)+1)*p))-1]
        observed=(paths.iloc[i]/scale).max() if i<len(paths) else np.nan
        bands.append([paths.index[i] if i<len(paths) else '1998-07',p,len(past),q,
                      int(observed<=q) if np.isfinite(observed) else None,(2*np.sinh(scale*q)).mean()])
        if i==len(paths):
            d=read(next(Path('.').glob('附件5*')))[cats].to_numpy()
            width=(scale*q).unstack()[cats].to_numpy()
            save(pd.DataFrame(dict(h=np.repeat(range(1,6),3),category=cats*5,
                lo=(d*np.exp(-width)).flatten(),hi=(d*np.exp(width)).flatten())),f'joint{int(p*100)}')
save(pd.DataFrame(bands,columns='origin level n q hit relative_width'.split()),'bands')
x=hist[inputs]
save(x.corr().reset_index(),'pearson')
save(x.corr(method='spearman').reset_index(),'spearman')
save(pd.DataFrame(dict(input=inputs,VIF=np.diag(np.linalg.inv(x.corr())),condition=np.linalg.cond((x-x.mean())/x.std()))),'vif')
# 真实重算：改变指定起点以后的销售与经营量
sys.path.insert(0,str(Path('forecast').resolve()))
import forecast
for n in [60,90,110]:
    probe=forecast.evaluate(n)
    ref=o[o.origin==hist.index[n-1]]
    assert set(probe)==set(ref.model)
    for k,pred in probe.items():
        base=ref[ref.model==k].pivot(index='h',columns='category',values='pred')[cats]
        np.testing.assert_allclose(pred,base,rtol=1e-10)
    print('扰动验证通过',n,len(probe))
