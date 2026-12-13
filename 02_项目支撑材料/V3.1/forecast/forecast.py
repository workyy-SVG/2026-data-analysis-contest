"""从附件1、5、6重建滚动回测、无未来投入的点预测和经验预报区间。"""
from pathlib import Path
from math import ceil
from expand import expanded
from extra import GRID,gridfit,alternatives
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd() / '2026年A题'
CATS = ['men', 'women', 'jewel']
MODELS = ['seasonal_naive', 'holt_winters', 'robust_trend', 'own_ar', 'joint_var']
H = 5


def monthly_trend(t):
    return np.column_stack((np.eye(12)[t % 12], t / 12.0))


def robust_trend(z):
    """季节固定效应和年线性趋势，逐品类作Huber迭代加权最小二乘。"""
    n = len(z)
    X = monthly_trend(np.arange(n))
    xf = monthly_trend(np.arange(n, n + H))
    raw = np.empty_like(z)
    future = np.empty((H, 3))
    for c in range(3):
        beta = np.linalg.lstsq(X, z[:, c], rcond=None)[0]
        for _ in range(40):
            e = z[:, c] - X @ beta
            mad = max(1e-8, 1.4826 * np.median(abs(e - np.median(e))))
            w = np.sqrt(np.minimum(1, 1.345 * mad / np.maximum(1e-10, abs(e))))
            new = np.linalg.lstsq(X * w[:, None], z[:, c] * w, rcond=None)[0]
            if np.max(abs(new - beta)) < 1e-8:
                beta = new
                break
            beta = new
        raw[:, c] = z[:, c] - X @ beta
        future[:, c] = xf @ beta
    return raw, future


def autoregression(raw, future, joint):
    """截尾、标准化后的季节回归残差做一阶自回归；递推所有未知品类。"""
    center = np.median(raw, axis=0)
    scale = np.maximum(1e-8, 1.4826 * np.median(abs(raw - center), axis=0))
    r = np.clip((raw - center) / scale, -3, 3)
    X, y = r[:-1], r[1:]
    if joint:
        A = np.linalg.solve(X.T @ X + 12 * np.eye(3), X.T @ y)
    else:
        A = np.diag((X * y).sum(axis=0) / ((X * X).sum(axis=0) + 12))
    p = r[-1]
    adjustment = []
    for _ in range(H):
        p = p @ A
        adjustment.append(center + p * scale)
    return future + np.array(adjustment)


def holt_winters(z):
    """对数加法季节阻尼趋势，前两年设定初值，随后按月更新。"""
    season = z[:24].reshape(2, 12, 3).mean(axis=0) - z[:24].mean(axis=0)
    trend = (z[12:24].mean(axis=0) - z[:12].mean(axis=0)) / 12
    level = z[12:24].mean(axis=0) + 5.5 * trend
    alpha, beta, gamma, phi = .15, .03, .15, .95
    for t in range(24, len(z)):
        j = t % 12
        old = level
        level = alpha * (z[t] - season[j]) + (1 - alpha) * (old + phi * trend)
        trend = beta * (level - old) + (1 - beta) * phi * trend
        season[j] = gamma * (z[t] - level) + (1 - gamma) * season[j]
    return np.array([level + sum(phi ** j for j in range(1, h + 1)) * trend +
                     season[(len(z) + h - 1) % 12] for h in range(1, H + 1)])


def common(z, cutoff=3.5):
    """品类的标准化偏差取有符号中位数，共用月份权重。"""
    t = np.arange(len(z) + H)
    design = monthly_trend(t)
    x = design[:-H]
    weight = np.ones(len(z))
    for _ in range(10):
        root = np.sqrt(weight[:,None])
        coef = np.linalg.lstsq(x*root, z*root, rcond=None)[0]
        residual = z - x @ coef
        centered = residual - np.median(residual, axis=0)
        scale = np.maximum(1e-7, 1.4826*np.median(abs(centered), axis=0))
        score = np.median(centered/scale, axis=1)
        weight = np.maximum(0, 1 - (score/cutoff)**2)**2
    drift = (design[-H:,-1,None]-x[:,-1].mean())*coef[-1]
    return np.exp(design[-H:] @ coef), weight, drift

def save(d, name):
    d.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig')

def evaluate(probe=None):
    df = pd.read_excel(next(DATA.glob('附件1*.xlsx')), sheet_name='MonthlyData')
    dates = pd.to_datetime(df.DATE_,format='%b %Y').dt.strftime('%Y-%m')
    assert list(dates)==list(pd.date_range('1989-01',periods=120,freq='MS').strftime('%Y-%m'))
    y = df[CATS].dropna().to_numpy()
    assert len(y)==115 and np.all(y>0)
    if probe:

        y[probe:] *= 1.61
        df.loc[probe:114, ["mail","print"]] *= 2
    results, intervals, loss, stored, old_path = [], [], {}, {}, {}
    expert_loss, tuning = {}, []
    decomp=[]
    histories={}
    learned=[]
    logs, trace, banks, shifts = {}, [], {}, []
    for n in range(36,116):
        z = np.log(y[:n])
        raw, trend = robust_trend(z)
        old = [y[n-12:n-7],np.exp(holt_winters(z)),np.exp(trend)]
        old.extend(np.exp(autoregression(raw,trend,j)) for j in (False,True))
        history = [v for k,v in loss.items() if k+H<=n]
        choice = np.argmin(np.mean(history,axis=0)) if history else 2
        scale = abs(y[12:n]-y[:n-12]).mean(axis=0)
        base, w, drift = common(z,4)
        damp = base*np.exp(-.10*drift)
        pool = [v for k,v in expert_loss.items() if k+H<=n]
        diff = np.sum(pool,axis=0) if pool else np.zeros(3)
        weight = 1/(1+np.exp(.25*diff))
        adaptive = weight*damp+(1-weight)*base
        forecast = (base+damp)/2
        tuning.append([dates[n-1],len(pool),*weight])
        if n+H<=len(y):
            actual = y[n:n+H]
            expert_loss[n] = ((abs(damp-actual)-abs(base-actual))/scale).mean(0)
        preds = dict(zip(MODELS,old))
        preds.update(previous=old[choice], shared=common(z)[0], tight=common(z,2.5)[0],
                     loose=common(z,5)[0], base4=base, damp=damp, equal=(base+damp)/2,
                     adaptive=adaptive, strong=base*np.exp(-.2*drift))
        if n+H<=len(y):
            loss[n] = (abs(np.array(old)-y[n:n+H])/scale).mean(axis=(1,2))
        preds.update(alternatives(z,df[['mail','page','phone','print','service']].iloc[:n].values,raw,trend))
        grid=gridfit(z)
        pool=[v for k,v in logs.items() if k+5<=n]
        losses=np.mean(pool,0) if pool else np.zeros((len(GRID),3))
        rank=np.argsort(losses.mean(1),kind='stable')
        idx=np.argsort(losses,axis=0,kind='stable')[:20]
        preds.update(grid_all=grid.mean(0),grid_best=grid[rank[0]],grid_top=grid[rank[:20]].mean(0),
                     grid_cat=np.column_stack([grid[idx[:,i],:,i].mean(0) for i in range(3)]),
                     sqrt=grid[94], log_local=grid[46], power_blend=(grid[94]+grid[46]+forecast)/3)
        preds['blend']=(preds['grid_top']+forecast)/2
        keep6=set()
        for power in (0,.5):
            keep6.update([i for i in rank if GRID[i][0]==power and GRID[i][3]>0][:6])
        trace.extend([[dates[n-1],len(pool),i,*GRID[i],losses[i].mean(),i in rank[:20],i in keep6] for i in range(len(GRID))])
        if n+5<=115:
            a=y[n:n+5]
            logs[n]=(abs(grid-a)/scale).mean(1)
        strata=[]
        for power in (0,.5):
            ids=[i for i in rank if GRID[i][0]==power and GRID[i][3]>0]
            strata.append(grid[ids[:6]].mean(0))
        preds['nested']=(strata[0]+strata[1]+forecast)/3
        preds.update(expanded(z,df[['mail','page','phone','print','service']].iloc[:n].values,w,preds,decomp,dates[n-1]))
        names=[k for k in preds if k not in ['power_blend','sqrt','log_local']]
        values=np.array([preds[k] for k in names])
        past=[k for k in banks if k+5<=n]
        loss_prefix=np.array([np.mean(np.abs(banks[k]-y[k:k+5])/np.mean(abs(y[12:k]-y[:k-12]),0),axis=1) for k in past])
        if len(past):
            risk=loss_prefix.mean(axis=(0,2))
            order=np.argsort(risk,kind='stable')
            scores=loss_prefix.mean(0)
        else:
            scores=np.zeros((len(names),3))
            risk=scores.mean(1)
            order=np.arange(len(names))
        banks[n]=values
        for count in [3,8,16]:
            preds['online'+str(count)]=values[order[:count]].mean(0)
            preds['special'+str(count)]=np.stack([values[np.argsort(scores[:,c])[:count],:,c].mean(0) for c in range(3)],1)
        for temp in [20,80]:
            weights=np.exp(-temp*(risk-risk.min()))
            preds['soft'+str(temp)]=np.average(values,axis=0,weights=weights)
        for size in [12,36,80]:
            err=np.array([np.log(y[k:k+5]/banks[k][names.index('nested')]) for k in past[-size:]])
            offset=np.median(err.mean(axis=1),axis=0) if len(err) else np.zeros(3)
            preds['bias'+str(size)]=preds['nested']*np.exp(.5*offset)
        # Tune correction amplitude solely on previously completed origins.
        params=np.arange(0,2.01,.25)
        def stretch(v):
            a,b=v['ref_weighted'],v['peak_print']
            return a*(b/a)**params[:,None,None]
        paths=stretch(preds)
        if past:
            e=np.mean([histories[k] for k in past],0)
        else:
            e=np.ones((len(params),3)); e[4]=0
        score=e.mean(1)
        ii=np.argmin(score)
        for key,alpha in [('cal_min',params[ii]),('cal_soft',np.average(params,weights=np.exp(-60*(score-score.min())))),
                          ('cal_class',params[np.argmin(e,axis=0)])]:
            preds[key]=preds['ref_weighted']*(preds['peak_print']/preds['ref_weighted'])**alpha
            learned.append([dates[n-1],len(past),key,*np.broadcast_to(alpha,(3,))])
        if n+5<=115:
            histories[n]=np.mean(abs(paths-y[n:n+5])/scale,1)
        shifts.extend([[dates[n-1],len(past),names[i],risk[i],j+1] for j,i in enumerate(order)])
        assert all(v.shape==(5,3) and np.isfinite(v).all() and v.min()>0 for v in preds.values())
        forecast=preds['media']
        if probe and n==probe:
            return preds
        if n==115:
            save(pd.DataFrame([[name,h+1,CATS[c],v[h,c]] for name,v in preds.items() for h,c in np.ndindex(5,3)],columns=['model','h','category','pred']),'future_candidates')

        if n>=60 and n<=110:
            for name,p in preds.items():
                for h,c in np.ndindex(5,3):
                    actual, point = y[n+h,c], p[h,c]
                    results.append([dates[n-1],dates[n+h],h+1,CATS[c],name,actual,point,
                                    abs(actual-point)/scale[c],200*abs(actual-point)/(actual+point)])
        if 60<=n<=110 or n==115:
            for h,c in np.ndindex(5,3):
                errors = [abs(np.log(y[k+h,c]/stored[k][h,c])) for k in stored if k+h<n]
                point = forecast[h,c]
                actual = y[n+h,c] if n<115 else np.nan
                row = dict(origin=dates[n-1],h=h+1,category=CATS[c],pred=point,y=actual,n_cal=len(errors))
                for p in [80,95]:
                    q = sorted(errors)[ceil((len(errors)+1)*p/100)-1]
                    lo,hi = point*np.exp(-q),point*np.exp(q)
                    penalty = 2*max(0,lo-actual,actual-hi)/(1-p/100)
                    row.update({f'lo{p}':lo,f'hi{p}':hi,f'coverage{p}':lo<=actual<=hi,
                                f'width{p}':hi-lo,f'IS{p}':(hi-lo+penalty)/scale[c]})
                    past = [abs(np.log(y[k+h,c]/old_path[k][h,c])) for k in old_path if k+h<n]
                    old_q = sorted(past)[ceil((len(past)+1)*p/100)-1]
                    old_lo,old_hi = old[choice][h,c]*np.exp(np.array([-old_q,old_q]))
                    miss = max(0,old_lo-actual,actual-old_hi)
                    row[f'old_IS{p}'] = (old_hi-old_lo+2*miss/(1-p/100))/scale[c]
                    row[f'old_cover{p}'] = old_lo<=actual<=old_hi
                intervals.append(row)
        old_path[n] = old[choice]
        stored[n] = forecast
    save(pd.DataFrame(trace,columns='origin windows id power slope season hinge smooth loss top20 nested'.split()),'grid_trace')
    save(pd.DataFrame(tuning,columns=['origin','count']+CATS),'tuning')
    save(pd.DataFrame(dict(date=dates[:115],weight=w)),'weights')
    d = pd.DataFrame(results,columns=['origin','target','h','category','model','y','pred','MASE','sMAPE'])
    save(pd.DataFrame(shifts,columns=['origin','complete','model','MASE','rank']),'ranking')
    save(pd.DataFrame(learned,columns=['origin','completed','model']+CATS),'calibration')
    save(d,'all_oof')
    from infer import inference
    inference(d)
    early=d[d.origin<'1996-08'].groupby('model')[['MASE','sMAPE']].mean()
    early=early.drop(index=['sqrt','log_local','power_blend']).sort_values(['MASE','sMAPE'])
    assert early.index[0]=='media'
    save(early.reset_index(),'screen')
    # Ex-post ablation only: scale the ad correction, without changing the selection.
    wide=d.pivot(index=['origin','h','category','y'],columns='model',values='pred').reset_index()
    abl=[]
    for label,sub in [('all',wide),('last15',wide[wide.origin>='1996-12'])]:
        for strength in [0,.25,.5,.75,1,1.25,1.5]:
            v=sub['ref_weighted']*(sub['media']/sub['ref_weighted'])**strength
            scale=np.array([abs(y[12:n]-y[:n-12]).mean(0) for n in range(60,111)])
            sc=np.array([scale[list(dates).index(o)-59,CATS.index(c)] for o,c in zip(sub.origin,sub.category)])
            abl.append([label,strength,(abs(v-sub.y)/sc).mean(),(200*abs(v-sub.y)/(v+sub.y)).mean()])
    save(pd.DataFrame(abl,columns=['period','strength','MASE','sMAPE']),'strength')
    save(pd.DataFrame(decomp,columns=['origin','h','category','base','ad_full','ad_peak','beta','adjusted']),'ad_path')
    features=pd.read_csv(OUT.parent/'audit/features.csv')
    check=[]
    for name in ['layers','dedup_all','feedback','delay_topic']:
        fields=['layer_'+k for k in ('mail','shop','staff','blank','unknown')] if name=='layers' else [name]
        for (cat,h),group in d[d.model=='media'].groupby(['category','h']):
            x=features[features.category==cat].set_index('origin').loc[group.origin,fields].values
            err=np.log(group.y.values/group.pred.values)
            for i in range(16,51):
                X=x[:i-h+1]
                z=X-X.mean(0)
                correction=(x[i]-X.mean(0))@np.linalg.solve(z.T@z+20*np.eye(len(fields)),z.T@err[:len(X)])
                row=group.iloc[i]
                y,p=row.y,row.pred
                ratio=np.exp(correction)
                scale=np.abs(df[cat].values[12:i+60]-df[cat].values[:i+48]).mean()
                check.append([name,cat,h,row.origin,row.MASE,abs(y-p*ratio)/scale,row.sMAPE,200*abs(y-p*ratio)/(y+p*ratio)])
    check=pd.DataFrame(check,columns='source category h origin base adj base_sm adj_sm'.split())
    save(check,'correction')
    save(check.groupby('source',as_index=False)[['base','adj','base_sm','adj_sm']].mean(),'correction_scores')
    save(d[d.origin>='1996-12'].groupby('model',as_index=False)[['MASE','sMAPE']].mean(),'final15')
    save(d.groupby(['model','target'],as_index=False)[['MASE','sMAPE']].mean(),'month_error')
    save(d[d.model=='media'].drop(columns='model'),'selected_oof')
    for keys in [['model'],['model','category'],['model','h'],['model','category','h']]:
        save(d.groupby(keys,as_index=False)[['MASE','sMAPE']].mean(),'_'.join(keys))
    save(d[d.origin.str.endswith('-07')].groupby('model',as_index=False)[['MASE','sMAPE']].mean(),'july')
    paired = d.groupby(['origin','model']).MASE.mean().unstack()
    contrasts = []
    rng = np.random.default_rng(20261211)
    for block in (3,5,12):
        starts = rng.integers(51,size=(5000,ceil(51/block),1))
        idx = ((starts+np.arange(block))%51).reshape(5000,-1)[:,:51]
        for key in ('nested','peak_all','mix_input','power_blend','sqrt','log_local','equal','grid_top','previous','seasonal_naive','own_ar','robust_trend','shared','adaptive','damp'):
            diff = (paired['media']-paired[key]).to_numpy()
            ci = np.quantile(diff[idx].mean(axis=1),[.025,.975])
            contrasts.append([block,key,diff.mean(),*ci,sum(diff<0)])
    save(pd.DataFrame(contrasts,columns=['block','rival','delta','lo','hi','wins']),'paired_comparisons')
    q = pd.DataFrame(intervals)
    oof = q.dropna()
    save(oof,'interval_oof')
    for key in ['category','h']:
        cols = ['coverage80','width80','IS80','coverage95','width95','IS95']
        save(oof.groupby(key,as_index=False)[cols].mean(),'interval_'+key)
    future = q[q.y.isna()].set_index(['h','category'])
    for i,name in [(5,'预测结果'),(6,'区间结果')]:
        result = pd.read_csv(next(DATA.glob(f'附件{i}*.csv')))
        for col in result.columns[1:]:
            c,_,metric = col.partition('_')
            result[col] = [future.loc[(h,c),metric or 'pred'] for h in range(1,6)]
        result.to_csv(OUT/f'附件{i}_{name}.csv',index=False,encoding='utf-8-sig',float_format='%.2f')
    for group,frame in [('early',d[d.origin<'1996-08']),('late',d[d.origin>='1996-08']),
                        ('no_sep97',d[d.target!='1997-09']),('dec',d[d.target.str.endswith('-12')])]:
        save(frame.groupby('model',as_index=False)[['MASE','sMAPE']].mean(),group)
if __name__ == '__main__':
    evaluate()




