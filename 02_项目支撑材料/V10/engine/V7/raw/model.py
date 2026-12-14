import locale; locale.setlocale(locale.LC_TIME,"C")
"""Historical decomposition, response elasticities and cross-category tests."""
from pathlib import Path
import json
import itertools
import math
import os
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
data_dir = os.environ.get('A_CONTEST_DATA')
DATA = (Path(data_dir) / '附件1_月度销售与经营数据.xlsx' if data_dir
        else next(Path.cwd().rglob('附件1_月度销售与经营数据.xlsx')))
CATS = ['men', 'women', 'jewel']
INPUTS = ['mail', 'page', 'phone', 'print', 'service']
df = pd.read_excel(DATA, sheet_name='MonthlyData').dropna(subset=CATS + INPUTS)
dates = pd.to_datetime(df.DATE_.str.title(), format='%b %Y')
months = dates.dt.month.to_numpy() - 1
t = np.arange(len(df))
calendar = np.column_stack([np.ones(len(t)), t / 12, np.eye(12)[months, 1:]])
log_y = np.log(df[CATS].to_numpy())
log_x = np.log(df[INPUTS].to_numpy())

def regress(a, b):
    """OLS with Bartlett HAC (six lags), with residual-d.f. adjustment."""
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    err = b - a @ beta
    scores = a * err[:, None]
    meat = scores.T @ scores
    for k in range(1, 7):
        term = scores[k:].T @ scores[:-k]
        meat += (1 - k / 7) * (term + term.T)
    bread = np.linalg.pinv(a.T @ a)
    cov = (len(b) / (len(b) - a.shape[1])) * bread @ meat @ bread
    return beta, err, cov

def components(y):
    """Iterate a 25-month tricube local-linear trend and calendar-month medians."""
    seasonal = np.zeros(12)
    robust = np.ones(len(y))
    trend = np.zeros(len(y))
    for _ in range(8):
        for i in t:
            d = t - i
            radius = np.partition(np.abs(d), 24)[24] + 1e-9
            w = (1 - np.minimum(1, np.abs(d) / radius) ** 3) ** 3 * robust
            a = np.column_stack([np.ones(len(t)), d])
            weights = np.sqrt(w)
            trend[i] = np.linalg.lstsq(a * weights[:, None], (y - seasonal[months]) * weights, rcond=None)[0][0]
        seasonal = np.array([np.median((y - trend)[months == i]) for i in range(12)])
        seasonal -= seasonal.mean()
        r = y - trend - seasonal[months]
        mad = np.median(np.abs(r - np.median(r)))
        robust = (1 - np.minimum(1, np.abs(r - np.median(r)) / (6 * mad)) ** 2) ** 2
    return trend, seasonal, r

def corr(a):
    return np.corrcoef(a.T)

summaries, betas, components_rows, pairs, lagtests = [], [], [], [], []
resids = []
for c, cat in enumerate(CATS):
    y = log_y[:, c]
    trend, seas, residual = components(y)
    scale = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    scores = (residual - np.median(residual)) / scale
    for i, date in enumerate(dates):
        components_rows.append([str(date)[:7], cat, float(np.exp(y[i])), float(np.exp(trend[i])), float(np.exp(seas[months[i]])), scores[i]])
    summaries.append(dict(category=cat, annual=100*np.expm1((trend[-1]-trend[0])*12/(len(y)-1)), peak=int(np.argmax(seas))+1, trough=int(np.argmin(seas))+1, peak_factor=float(np.exp(max(seas))), trough_factor=float(np.exp(min(seas))), seasonal_strength=max(0,1-np.var(residual)/np.var(seas[months]+residual)),anomalies={str(dates.iloc[i])[:7]:round(scores[i],2) for i in t[np.abs(scores)>3.5]}))
    for spec, a, target in [('current',np.column_stack([calendar,log_x]),y),('lag1',np.column_stack([calendar[1:],log_x[:-1]]),y[1:])]:
        b, e, v = regress(a,target)
        if spec=='current':
            resids.append(e)
        for j, name in enumerate(INPUTS):
            idx = a.shape[1]-5+j
            se = np.sqrt(v[idx,idx])
            betas.append([cat,spec,name,b[idx],b[idx]-1.96*se,b[idx]+1.96*se])
    # Test lagged sales of the other two categories conditional on all current
    # inputs, calendar, trend and own lag. This is a historical diagnostic.
    others = [j for j in range(3) if j!=c]
    a = np.column_stack([calendar[1:],log_x[1:],y[:-1],log_y[:-1,others]])
    b,e,v=regress(a,y[1:])
    wald=b[-2:] @ np.linalg.pinv(v[-2:,-2:]) @ b[-2:]
    lagtests.append([cat,wald,math.exp(-wald/2)])
for i,j in itertools.combinations(range(3),2):
    r,s=resids[i],resids[j]
    correlations=np.array([np.corrcoef(r,np.roll(s,k))[0,1] for k in t])
    p=np.mean(np.abs(correlations)>=abs(correlations[0])-1e-12)
    pairs.append([CATS[i],CATS[j],corr(df[CATS].to_numpy())[i,j],correlations[0],p])
resx=log_x-calendar@np.linalg.lstsq(calendar,log_x,rcond=None)[0]
summary=dict(decomposition=summaries, residual_pairs=pairs,crosslag=lagtests,raw_vif=np.diag(np.linalg.inv(corr(log_x))).tolist(),partial_vif=np.diag(np.linalg.inv(corr(resx))).tolist(),raw_corr=corr(df[INPUTS].to_numpy()).round(4).tolist())
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
pd.DataFrame(components_rows,columns=['month','category','observed','trend','season_index','robust_z']).to_csv(OUT/'components.csv',index=False)
pd.DataFrame(betas,columns=['category','spec','input','estimate','lo95','hi95']).to_csv(OUT/'response.csv',index=False)
