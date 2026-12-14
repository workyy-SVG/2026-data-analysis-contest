from core import *
import shutil
ref=hist[103:108]
np.testing.assert_allclose(ref,pd.read_csv(old/'reference.csv')[X])
r=pd.read_csv(old/'response/response.csv')
beta=np.array([r[r.spec==s].pivot(index='input',columns='category',values='estimate').loc[X,C].values for s in ['current','lag1']])
base=pred[-1]*np.exp(np.log(ref/np.median([hist[-k:-k+5] for k in [12,24,36]],0))@beta[0])
rat=actual[o]/pred[o]
shock=base.copy()
shock[1]*=[.2,.6,.5]
paths=np.concatenate([base*rat/rat.mean(0),shock[None]])
w=paths.mean(0)
# Expected gain is separable by resource and by month.
def gain(j,x):
    v=np.asarray(x)/ref[:,j]
    return sum(np.pad(((v[..., :5-lag,None]**b[j]-1)*w[lag:]).sum(-1),[(0,0)]*(v.ndim-1)+[(0,lag)]) for lag,b in enumerate(beta))*5/12
def replay(plan):
    gains=[]
    contributions=np.zeros((5,5))
    floors=[]
    for lag,b in enumerate(beta):
        t=np.expm1(np.log(plan/ref)[:,:,None]*b)
        contributions[lag:]+=5/12*(w[lag:,None,:]*t[:5-lag]).sum(2)
        for j in range(6):
            diff=(t.sum(1)-(t[:,j] if j<5 else 0))[:5-lag]
            gains.extend((paths[:,lag:]*diff).sum((1,2)))
            floors.extend((base[lag:]*diff).sum(1)/base[lag:].sum(1))
    g=np.sort(gains)
    np.testing.assert_allclose(contributions.sum(),g.mean(),atol=1e-6)
    return g.mean(),(g[:31].sum()+.2*g[31])/31.2,1+min(floors),contributions
def certificate(j):
    # Bound f'' above on each of 256 intervals by summing termwise maxima.
    edges=np.linspace(hist[:,j].min(),hist[:,j].max(),257)
    terms=[]
    for lag,b in enumerate(beta):
        e=b[j]
        x=edges[:,None,None]
        d=w[lag:]*e*(e-1)*(x/ref[:5-lag,j,None])**e/x**2
        terms.append(np.pad(np.maximum(d[1:],d[:-1]).sum(-1),((0,0),(0,lag))))
    return (sum(terms)*5/12).max(0)
def solve(j):
    unit=100 if j==3 else 1
    low,high=np.rint([hist[:,j].min()*unit,hist[:,j].max()*unit]).astype(int)
    def marginal(k):
        # Stable difference per full input unit, on the grid k -> k+1.
        return sum(np.pad((w[lag:]*(k[:5-lag,None]/unit/ref[:5-lag,j,None])**b[j]*
                     np.expm1(b[j]*np.log1p(1/k[:5-lag,None]))).sum(1),(0,lag)) for lag,b in enumerate(beta))*unit*5/12
    if j in (0,3):
        bound=certificate(j)
        assert np.all(bound<0),bound
        budget=int(round(ref[:,j].sum()*unit))
        def demand(price):
            a=np.full(5,low)
            b=np.full(5,high)
            while np.any(a<b):
                mid=(a+b)//2
                up=(marginal(mid)>price)&(a<b)
                a=np.where(up,mid+1,a)
                b=np.where(up,b,mid)
            return a
        left,right=0.,max(marginal(np.full(5,low)))+1
        for _ in range(60):
            price=(left+right)/2
            if demand(price).sum()>budget:left=price
            else:right=price
        k=demand(right)
        while k.sum()<budget:
            inc=np.where(k<high,marginal(k),-np.inf)
            if inc.max()<=0:break
            k[inc.argmax()]+=1
        last=np.where(k>low,marginal(k-1),np.inf)
        nxt=np.where(k<high,marginal(k),-np.inf)
        assert min(last)>=max(0,max(nxt))-1e-9
        assert k.sum()==budget or max(nxt)<=0
        upper=last
        for h in range(5):proof.append([X[j],8+h,bound[h],last[h],nxt[h],k.sum(),budget])
    else:
        domain=np.arange(low,high+1)
        values=gain(j,domain[:,None])
        k=domain[values.argmax(0)]
        savings=k-domain[:,None]
        upper=np.divide(values.max(0)-values,savings,out=np.full_like(values,np.inf),where=savings>0).min(0)
    for h,(v,a,c) in enumerate(zip(k,marginal(k),upper)):
        margins.append([X[j],8+h,v/unit,a if v<high else np.nan,c])
    return k/unit,min(upper)
def write(plan,key):
    doc=pd.read_csv(old/'reference.csv')[['DATE_']]
    for i,k in enumerate(X):doc[k]=plan[:,i] if i==3 else plan[:,i].astype(int)
    doc.to_csv(out/(key+'.csv'),index=False,encoding='utf-8-sig',float_format='%.2f')
proof=[];margins=[];costs=[];single=[]
best=ref.copy()
for j,key in enumerate(X):
    best[:,j],upper=solve(j)
    costs.append([key,0,upper])
    plan=ref.copy()
    plan[:,j]=best[:,j]
    g,t,f,_=replay(plan)
    single.append([key,g,100*g/w.sum(),t,f])
    write(plan,'only_'+key)
save(costs,'resource lower upper','costs')
save(margins,'resource month optimal next_per_unit cheaper_threshold','marginal')
save(proof,'resource month curvature_upper last next total_grid cap_grid','certificate')
save(sorted(single,key=lambda r:-r[1]),'resource gain pct tail floor','single')
write(best,'附件7_配置方案')
for i in [5,6]:shutil.copy(next(src.glob(f'附件{i}*')),out)
rows=[];monthly=[]
for name in ['official','expected','balanced','guard']:
    z=best if name=='official' else pd.read_csv(src/(name+'.csv'))[X].values
    g,t,f,con=replay(z)
    rows.append([name,g,t,f])
    for h in range(5):
        start=w[h].sum()
        gain_h=con[h].sum()
        monthly.append([name,h+8,start,start+gain_h,gain_h,100*gain_h/start,*ref[h],*z[h],*con[h]])
save(rows,'plan mean tail floor','tradeoff')
save(monthly,'plan month baseline sales gain pct '+' '.join(k+j for k in ['old_','new_','gain_'] for j in X),'monthly')
np.testing.assert_allclose(rows[0][1],sum(x[1] for x in single))
print(rows,costs)
