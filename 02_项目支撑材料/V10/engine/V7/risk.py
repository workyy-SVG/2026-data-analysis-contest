from common import *

p = np.load(out/'forecast.npy')
e = np.log(actual/p)
rng = np.random.default_rng(601)
rows,bands,params = [],[],[]
doc = dates.copy()
def quant(a,q):
    k = int(np.ceil((len(a)+1)*q))
    return np.sort(a,axis=0)[k-1]
def volatility(i):
    # Fixed at origin. High historical variability increases downside protection.
    r = np.ones((5,3))
    for h,m in enumerate(months[i]):
        u = np.diff(np.log(sales[m-1:N[i]:12]),axis=0)
        r[h] += np.maximum(abs(u).max(0)-.35,0)
    return r
vol = np.array([volatility(i) for i in range(len(N))])
for i in np.where(((N>=83)&(N<=110))|(N==115))[0]:
    past = e[24:i-4]
    m = len(past)
    # Intercept-only log residual regression. Refit on moving blocks.
    idx = ((rng.integers(m,size=(5000,m//5+1,1))+np.arange(5))%m).reshape(5000,-1)[:,:m]
    b = past[idx].mean(1)
    for h,j in np.ndindex(5,3):
        params.append([N[i],h+1,C[j],past[:,h,j].mean(),*np.quantile(b[:,h,j],[.025,.975])])
    draw = b + past[rng.integers(m,size=5000)]-past.mean(0)
    for q in [.8,.95]:
        r = quant(abs(past),q)
        joint = quant(abs(past).max((1,2)),q)
        adj = quant((abs(past)/vol[24:i-4]).max((1,2)),q)*vol[i]
        l,u = np.quantile(draw,[(1-q)/2,(1+q)/2],axis=0)
        # Retrospective model development. At prediction time use completed paths only.
        sq=quant(abs(np.expm1(past/2)),q)
        rel=quant(abs(np.expm1(past)),q)
        low_log,high_log=-r.copy(),r.copy()
        for j,method in enumerate(['log','sqrt','sqrt'] if q==.8 else ['sqrt','relative','log']):
            if method!='log':
                t,power=(sq[:,j],2) if method=='sqrt' else (rel[:,j],1)
                low_log[:,j]=power*np.log(np.maximum(1e-8,1-t))
                high_log[:,j]=power*np.log1p(t)
        groups = {'original':(-r,r),'marginal':(low_log,high_log),'joint':(-joint,joint),'scaled':(-adj,adj),
                  'bootstrap':(np.minimum(l,0),np.maximum(u,0))}
        lo = np.full((5,3),-joint)
        for h,month in enumerate(months[i]):
            z = sales[month-1:N[i]:12]
            if (abs(np.diff(np.log(z),axis=0))>np.log(1.5)).any():
                lo[h] = np.minimum(lo[h],np.log(.1))
        groups['stress'] = lo,joint
        for name,(a,bound) in groups.items():
            low,high = p[i]*np.exp(a),p[i]*np.exp(bound)
            if N[i]==115:
                for h,j in np.ndindex(5,3):
                    bands.append([name,q,h+1,C[j],low[h,j],high[h,j]])
                if name=='marginal':
                    for j,c in enumerate(C):
                        doc[f'{c}_lo{int(q*100)}'] = np.floor(low[:,j]*100)/100
                        doc[f'{c}_hi{int(q*100)}'] = np.ceil(high[:,j]*100)/100
                continue
            hit = (actual[i]>=low)&(actual[i]<=high)
            width = high-low
            score = width+2/(1-q)*(np.maximum(low-actual[i],0)+np.maximum(actual[i]-high,0))
            rows.append([N[i],name,q,m,hit.mean(),int(hit.all()),width.mean(),(width/p[i]).mean(),score.mean()])
save(rows,'n method q m marginal joint width relative_width winkler','coverage')
save(bands,'method q h category lo hi','bands')
save(params,'n h category intercept lo hi','bootstrap')
submit(6,doc)
print(pd.read_csv(out/'coverage.csv').query('q==.95').groupby('method')[['marginal','joint','relative_width','winkler']].mean())

# Calibrate the path norm. The reported band is the rectangular projection,
# not the coverage of the smaller norm ball. All scores use completed paths.
experiments=[]
newbands=[]
for i in np.where(((N>=83)&(N<=110))|(N==115))[0]:
    z = actual[24:i-4]/p[24:i-4]
    for name,score in [('relative',z-1),('sqrt',2*(np.sqrt(z)-1)),
                       ('asymmetric',np.where(z>=1,z-1,2*(np.sqrt(z)-1)))]:
        for order in (2,3,4,5,6,np.inf):
            norms = np.linalg.norm(score.reshape(len(z),15),ord=order,axis=1)
            for q in [.8,.95]:
                radius = quant(norms,q)
                low = p[i]*(max(0,1-radius) if name=='relative' else max(0,1-radius/2)**2)
                high = p[i]*((1+radius/2)**2 if name=='sqrt' else 1+radius)
                if N[i]==115:
                    if name=='asymmetric' and order==2:
                        for h,j in np.ndindex(5,3):
                            newbands.append([q,h+1,C[j],low[h,j],high[h,j]])
                    continue
                hit = (actual[i]>=low)&(actual[i]<=high)
                w = high-low
                loss = w+2/(1-q)*(np.maximum(low-actual[i],0)+np.maximum(actual[i]-high,0))
                experiments.append([N[i],name,order,q,len(z),radius,int(hit.all()),hit.mean(),w.mean(),(w/p[i]).mean(),loss.mean(),low.min()])
save(experiments,'n transform order q m radius joint marginal width relative_width winkler min_low','calibration_search')
save(newbands,'q h category lo hi','joint_candidate')
t = pd.read_csv(out/'calibration_search.csv')
test = t.query("transform=='asymmetric' and order==2 and q==.95")
old = pd.read_csv(out/'coverage.csv').query("method=='joint' and q==.95")
for col in ['width','relative_width','winkler']:
    assert test[col].mean()<=old[col].mean()
assert test.joint.sum()>=27 and test.min_low.min()>0
print(test.mean(numeric_only=True))
