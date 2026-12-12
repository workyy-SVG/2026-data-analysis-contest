"""从附件1、5、6重建滚动回测、无未来投入的点预测和经验预报区间。"""
from pathlib import Path
from math import ceil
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

def evaluate():
    df = pd.read_excel(next(DATA.glob('附件1*.xlsx')), sheet_name='MonthlyData')
    dates = pd.to_datetime(df.DATE_,format='%b %Y').dt.strftime('%Y-%m')
    assert list(dates)==list(pd.date_range('1989-01',periods=120,freq='MS').strftime('%Y-%m'))
    y = df[CATS].dropna().to_numpy()
    assert len(y)==115 and np.all(y>0)
    results, intervals, loss, stored, old_path = [], [], {}, {}, {}
    expert_loss, tuning = {}, []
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
    save(pd.DataFrame(tuning,columns=['origin','count']+CATS),'tuning')
    save(pd.DataFrame(dict(date=dates[:115],weight=w)),'weights')
    d = pd.DataFrame(results,columns=['origin','target','h','category','model','y','pred','MASE','sMAPE'])
    save(d,'all_oof')
    save(d[d.model=='equal'].drop(columns='model'),'selected_oof')
    for keys in [['model'],['model','category'],['model','h'],['model','category','h']]:
        save(d.groupby(keys,as_index=False)[['MASE','sMAPE']].mean(),'_'.join(keys))
    save(d[d.origin.str.endswith('-07')].groupby('model',as_index=False)[['MASE','sMAPE']].mean(),'july')
    paired = d.groupby(['origin','model']).MASE.mean().unstack()
    contrasts = []
    rng = np.random.default_rng(20261211)
    for block in (3,5,12):
        starts = rng.integers(51,size=(5000,ceil(51/block),1))
        idx = ((starts+np.arange(block))%51).reshape(5000,-1)[:,:51]
        for key in ('previous','seasonal_naive','own_ar','robust_trend','shared','adaptive','damp'):
            diff = (paired.equal-paired[key]).to_numpy()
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


