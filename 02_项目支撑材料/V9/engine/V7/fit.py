from common import *
from scipy.optimize import minimize

def fit(i,y,p):
    k = max(i-4,0)
    err = np.log(p[:,:k]/y[:k])
    w = np.ones((6,3))/6
    if k>=12:
        a = np.exp(-np.minimum(abs(err),.5).mean((1,2))/.03)
        w = .5*w+.5*a/a.sum(0)
    ws = [w]
    if k>=8:
        for lam in [.0001,.002]:
            u = w.copy()
            for j in range(3):
                e = err[:,:,:,j].reshape(6,-1)
                def obj(t):
                    r = t@e
                    loss = np.sqrt(r*r+.025**2)
                    return loss.mean()+lam*((t-w[:,j])**2).sum(), e@(r/loss)/len(r)+2*lam*(t-w[:,j])
                res = minimize(obj,w[:,j],jac=True,method='SLSQP',bounds=[(0,1)]*6,
                               constraints={'type':'eq','fun':lambda t:t.sum()-1},tol=1e-9)
                assert res.success
                u[:,j] = res.x
            ws.append(u)
    else:
        ws += [w,w]
    # Calendar specialist uses past targets only, with one median per distinct year.
    forecasts = [np.exp((a[:,None]*np.log(p[:,i])).sum(0)) for a in ws]
    special = forecasts[0].copy()
    for h,m in enumerate(months[i]):
        past = np.flatnonzero(months[:k,h]==m)
        if len(past):
            offset = np.clip(-np.median(err[:,past,h],axis=(0,1)),-.15,.15)*len(past)/(len(past)+6)
            special[h] *= np.exp(offset*np.array([m==9,m==9,True]))
    return np.stack(forecasts+[special]),np.stack(ws)

def run():
    candidates,weights = map(np.array,zip(*(fit(i,actual,raw) for i in range(len(N)))))
    pd.DataFrame(weights[:,0].reshape(len(N),-1),index=N,columns=[k+'_'+c for k in pool for c in C]).to_csv(src/'weights.csv')
    chosen,log = [],[]
    for i,n in enumerate(N):
        k = max(i-4,0)
        if i>=24:
            test = fit(i,actual[:k],raw[:,:i+1])
            np.testing.assert_allclose(test[0],candidates[i])
            np.testing.assert_allclose(test[1],weights[i])
        # Internal folds have themselves been fitted before their own labels.
        costs = sm(actual[:k,None],candidates[:k]).mean((0,2)) if k else np.zeros((4,3))
        ids = (costs+np.array([0,.1,.1,.1])[:,None]).argmin(0) if k>=12 else np.zeros(3,int)
        chosen.append(np.stack([candidates[i,t,:,j] for j,t in enumerate(ids)],axis=1))
        for j,c in enumerate(C):
            log.append([n,c,k,ids[j],*costs[:,j],*weights[i,ids[j]%3,:,j]])
    save(log,'n category completed rule V5 weak strong calendar '+' '.join(pool),'selection')
    pred = np.array(chosen)
    rows = []
    scale = np.array([abs(sales[12:n]-sales[:n-12]).mean(0) for n in N])
    for model,p in [('V4',cube('specialist')),('rolling',cube('rolling')),('V5',candidates[:,0]),
                    ('weak',candidates[:,1]),('strong',candidates[:,2]),('calendar',candidates[:,3]),('nested',pred),('V7',candidates[:,0])]:
        s = sm(actual,p)
        ma = abs(actual-p)/scale[:,None]
        for label,mask in [('all',o),('recent',o&(N>=96)),('July',o&(N%12==7)),('disjoint',o&(N%5==0)),
                           ('Sep',o[:,None]&(months==9)),('nonSep',o[:,None]&(months!=9))]:
            rows.append([model,label,s[mask].size,ma[mask].mean(),s[mask].mean()])
        rows.append([model,'jewel',255,ma[o,:,2].mean(),s[o,:,2].mean()])
    save(rows,'model slice count MASE sMAPE','scores')
    np.save(out/'nested.npy',pred)
    pred = candidates[:,0]
    np.save(out/'forecast.npy',pred)
    d = dates.copy()
    d[C] = pred[-1].round(2)
    submit(5,d)
    rng = np.random.default_rng(60)
    rows = []
    for name,p in [('V4',cube('specialist')),('rolling',cube('rolling')),('V5',candidates[:,0])]:
        diff = (sm(actual[o],pred[o])-sm(actual[o],p[o])).mean((1,2))
        for block in [3,5,10,12]:
            idx = ((rng.integers(51,size=(5000,51//block+1,1))+np.arange(block))%51).reshape(5000,-1)[:,:51]
            rows.append([name,block,diff.mean(),(diff<0).mean(),*np.quantile(diff[idx].mean(1),[.025,.975])])
    save(rows,'baseline block delta wins lo hi','paired')

if __name__=='__main__':
    run()
