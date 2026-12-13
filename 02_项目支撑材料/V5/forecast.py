from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
src = root.parent/'V4'/'成果'
if (root/'inputs').exists():
    src = root/'inputs'
out = root/'results'
out.mkdir(exist_ok=True)
C = ['men','women','jewel']
X = ['mail','page','phone','print','service']
events = pd.read_csv(src/'events.csv')
sales = events.pivot(index='origin', columns='category', values='sales')[C].values
assert sales.shape == (115,3)
N = np.arange(36,116)
months = (N[:,None]+np.arange(5))%12+1
pool = ['media','anchored','hierarchy','lgb','xgb','staff']
data = pd.read_csv(src/'prefix4.csv')
def cube(model, key='pred'):
    d = data[data.model==model].pivot(index=['n','h'],columns='category',values=key)
    assert d.index.equals(pd.MultiIndex.from_product([N,range(1,6)]))
    return d[C].values.reshape(-1,5,3)

actual = cube('media','y')
raw = np.stack([cube(m) for m in pool])
assert np.isfinite(raw).all() and raw.min()>0
for i,n in enumerate(N[:-5]):
    np.testing.assert_allclose(actual[i],sales[n:n+5])

def predict(i,y,p,history):
    # Only completed paths can affect weights or residual corrections.
    end = max(0,i-4)
    errors = np.abs(np.log(y[:end]/p[:,:end]))
    weights = np.ones((len(pool),3))/len(pool)
    if end>=12:
        loss = np.minimum(errors,.5).mean((1,2))
        w = np.exp(-loss/.03)
        weights = .5*weights+.5*w/w.sum(0)
    base = np.exp((weights[:,None,:]*np.log(p[:,i])).sum(0))
    result = base.copy()
    for h,m in enumerate(months[i]):
        same = history[m-1::12]
        # Robust local level shift estimated without the target month.
        growth = np.median(np.log(history[-12:]/history[-24:-12]),0)
        anchor = np.median(same[-3:]*np.exp(np.arange(3,0,-1)[:,None]*growth),0)
        if m==9:
            result[h] = np.sqrt(base[h]*anchor)
        # Jewelry bias by month, shrink one observation per year toward zero.
        past = np.flatnonzero(months[:end,h]==m)
        if len(past):
            bias = np.median(np.log(y[past,h,2]/p[:,past,h,2]))
            result[h,2] *= np.exp(np.clip(bias,-.2,.2)*len(past)/(len(past)+4))
    return result,base,weights

def quant(a,q):
    k = int(np.ceil((len(a)+1)*q))
    assert k<=len(a)
    return np.sort(a,axis=0)[k-1]

def run():
    pred,base,w = map(np.array,zip(*(predict(i,actual,raw,sales[:n]) for i,n in enumerate(N))))
    # Nested online combination of three fixed rules. All candidates are prequential.
    equal = np.exp(np.log(raw).mean(0))
    med = np.median(raw,axis=0)
    rules = np.stack([base,equal,med])
    def combine(i,y,models):
        end = max(0,i-4)
        if end<12:
            return np.ones((3,3))/3
        e = 200*abs(y[:end]-models[:,:end])/(y[:end]+models[:,:end])
        by_origin = e.mean(2)
        cost = .8*by_origin.mean(1)+.2*np.sort(by_origin,axis=1)[:,-max(1,end//5):].mean(1)
        z = np.exp(-(cost-cost.min(0))/.5)
        return z/z.sum(0)
    mix = np.array([combine(i,actual,rules) for i in range(len(N))])
    final = np.exp((mix.transpose(1,0,2)[:,:,None,:]*np.log(rules)).sum(0))
    pd.DataFrame(mix.reshape(len(N),-1),index=N,columns=[m+'_'+c for m in ['dynamic','equal','median'] for c in C]).to_csv(out/'selection.csv')
    for i,n in enumerate(N[24:],24):
        fake = actual.copy()
        fake[i-4:] = np.nan
        np.testing.assert_array_equal(combine(i,fake,rules[:,:i+1]),mix[i])
        check = predict(i,fake,raw[:,:i+1],sales[:n])
        for v,u in zip(check,(pred[i],base[i],w[i])):
            np.testing.assert_array_equal(v,u)
    pd.DataFrame(w.reshape(len(N),-1),index=N,columns=[m+'_'+c for m in pool for c in C]).to_csv(out/'weights.csv')
    scales = np.array([abs(sales[12:n]-sales[:n-12]).mean(0) for n in N])
    o = (N>=60)&(N<=110)
    rows,details = [],[]
    for name,p in [('V4',cube('specialist')),('rolling',cube('rolling')),('V5',base),('equal',equal),('median',med),('nested',final),('challenger',pred)]:
        sm = 200*abs(actual-p)/(actual+p)
        ma = abs(actual-p)/scales[:,None]
        for label,mask in [('all',o),('recent',o&(N>=96)),('July',o&(N%12==7)),('disjoint',o&(N%5==0))]:
            rows.append([name,label,mask.sum()*15,ma[mask].mean(),sm[mask].mean()])
        for label,mask in [('Sep',months==9),('other',months!=9),('Sep97',N[:,None]+np.arange(5)==104)]:
            mask = mask&o[:,None]
            rows.append([name,label,mask.sum()*3,ma[mask].mean(),sm[mask].mean()])
        rows.append([name,'jewel',255,ma[o,:,2].mean(),sm[o,:,2].mean()])
        for i,h in zip(*np.where(o[:,None]&(months==9))):
            for j,c in enumerate(C):
                details.append([name,N[i],h+1,1989+(N[i]+h)//12,c,actual[i,h,j],p[i,h,j],sm[i,h,j]])
    pd.DataFrame(rows,columns=['model','slice','count','MASE','sMAPE']).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(details,columns=['model','n','h','year','category','actual','prediction','sMAPE']).to_csv(out/'September.csv',index=False)
    pred = base
    ratios = actual/pred
    np.save(out/'paths.npy',ratios[o])
    dates = pd.read_csv(src/'allocation/reference.csv')[['DATE_']]
    dates[C] = pred[-1].round(2)
    dates.to_csv(out/'附件5_预测结果.csv',index=False,encoding='utf-8-sig')
    scores = abs(np.log(ratios))
    report, bands = [],[]
    for i in np.where(((N>=83)&(N<=110))|(N==115))[0]:
        past = scores[24:i-4]
        # Scale from prior realized sales only, fixed at each historical origin.
        def seasonal_scale(k):
            scale = np.ones((5,3))
            for h,m in enumerate(months[k]):
                z = np.log(sales[m-1:N[k]:12])
                scale[h] += np.maximum(0, np.max(abs(np.diff(z,axis=0)),axis=0)-.35)*3
            return scale
        scales_past = np.array([seasonal_scale(k) for k in range(24,i-4)])
        for kind in ['marginal','joint','seasonal','stress']:
            for q in [.8,.95]:
                r = quant(past if kind=='marginal' else past.max((1,2)),q)
                if kind=='seasonal':
                    r = quant((past/scales_past).max((1,2)),q)*seasonal_scale(i)
                lo,hi = pred[i]*np.exp(-r),pred[i]*np.exp(r)
                if kind=='stress':
                    for h,m in enumerate(months[i]):
                        hist = sales[m-1:N[i]:12]
                        change = hist[1:]/hist[:-1]
                        if ((change<.6)|(change>1.5)).any():
                            lo[h] = np.minimum(lo[h],.1*pred[i,h])
                            hi[h] = np.maximum(hi[h],2*pred[i,h])
                hit = (actual[i]>=lo)&(actual[i]<=hi)
                if N[i]<115:
                    report.append([N[i],kind,q,len(past),hit.mean(),int(hit.all()),((hi-lo)/pred[i]).mean(),
                                   ((hi-lo+2/(1-q)*(np.maximum(lo-actual[i],0)+np.maximum(actual[i]-hi,0)))/pred[i]).mean()])
                else:
                    for h in range(5):
                        for j,c in enumerate(C):
                            bands.append([kind,q,h+1,c,lo[h,j],hi[h,j]])
                    if kind=='marginal':
                        for j,c in enumerate(C):
                            dates[c+'_lo'+str(int(q*100))] = np.floor(lo[:,j]*100)/100
                            dates[c+'_hi'+str(int(q*100))] = np.ceil(hi[:,j]*100)/100
    dates.drop(columns=C).to_csv(out/'附件6_区间结果.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(report,columns=['n','type','q','m','coverage','joint','relative_width','relative_interval_score']).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(bands,columns=['type','q','h','category','lo','hi']).to_csv(out/'bands.csv',index=False)

if __name__=='__main__':
    run()
