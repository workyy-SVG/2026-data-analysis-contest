"""Mixed integer outer approximation of the two-response tail model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
X=['mail','page','phone','print','service']
C=['men','women','jewel']
hist=pd.read_csv('events.csv')
lo,hi=hist[X].min().values,hist[X].max().values
cap=(hist.phone/hist.service).max()
ref=pd.read_csv('allocation/reference.csv')[X].values
chosen=pd.read_csv('submission/附件7_配置方案.csv')[X].values
B=np.array(json.loads(Path('allocation/summary.json').read_text())['base_by_category'])
o=pd.read_csv('forecast/selected_oof.csv')
e=o.assign(r=o.y/o.pred).pivot(index='origin',columns=['h','category'],values='r')
r=e[pd.MultiIndex.from_product([range(1,6),C])].values.reshape(-1,5,3)
paths=B*r/r.mean(0)/10000
est=pd.read_csv('response/response.csv')
coef=[est[est.spec==key].pivot(index='input',columns='category',values='estimate').loc[X,C].values for key in ['current','lag1']]

def score(x,repair=False):
    penalty=0
    assert (x>=lo-1e-7).all() and (x<=hi+1e-7).all()
    assert (x[:,2]<=cap*x[:,4]+1e-6).all()
    assert (x.sum(0)[[0,3]]<=ref.sum(0)[[0,3]]+1e-6).all()
    values=[]
    for lag,b in enumerate(coef):
        effect=np.expm1(np.log(x/ref)[:5-lag,:,None]*b).sum(1)
        baseline=B[lag:]
        if (baseline*(effect+.05)).sum(1).min() < -1e-6:
            if not repair: return -np.inf
            penalty+=np.maximum(0,-(baseline*(effect+.05)).sum(1)).sum()
        gain=(paths[:,lag:]*effect).sum((1,2))
        values.append(np.sort(gain)[:6].mean()*10000)
    return min(values)-20*penalty

lb=[];ub=[];integer=[];ii=[];jj=[];vv=[];rhs=[]
def variable(l=-np.inf,h=np.inf,discrete=0):
    lb.append(l);ub.append(h);integer.append(discrete)
    return len(lb)-1
def constraint(terms,b):
    for j,v in terms:
        ii.append(len(rhs));jj.append(j);vv.append(v)
    rhs.append(b)
obj=variable()
alloc={}
pieces={}
for m,j in np.ndindex(5,5):
    # time/quantity coefficients rescaled to keep MILP stable
    scale=hi[j]
    alloc[m,j]=variable(lo[j]/scale,1)
    edges=np.unique(np.r_[np.geomspace(lo[j],hi[j],13),ref[m,j],chosen[m,j]])
    parts=[]
    for l,h in zip(edges,edges[1:]):
        if h-l<1e-8: continue
        z=variable(0,1,1)
        w=variable(0,1)
        constraint([(w,1),(z,-1)],0)
        parts.append((l,h,z,w))
    for sign in [1,-1]:
        constraint([(z,sign) for _,_,z,_ in parts],sign)
        constraint([(alloc[m,j],-sign)]+[(i,sign*v/scale) for l,h,z,w in parts for i,v in [(z,l),(w,h-l)]],0)
    pieces[m,j]=parts
for j in [0,3]:
    constraint([(alloc[m,j],1) for m in range(5)],ref[:,j].sum()/hi[j])
for m in range(5):
    constraint([(alloc[m,2],hi[2]),(alloc[m,4],-cap*hi[4])],0)
for lag,b in enumerate(coef):
    impacts={}
    for m,j in np.ndindex(5-lag,5):
        # Convex powers lie below the chord. Concave powers lie below the midpoint tangent.
        for l,h,z,w in pieces[m,j]:
            a=b[j]
            mid=(l+h)/2
            f=(mid/ref[m,j])**a
            slope=f*a/mid
            left=np.where((a>0)&(a<1),f+slope*(l-mid),(l/ref[m,j])**a)
            right=np.where((a>0)&(a<1),f+slope*(h-mid),(h/ref[m,j])**a)
            impacts[z]=(m+lag,left-1)
            impacts[w]=(m+lag,right-left)
    for m in range(lag,5):
        constraint([(i,-float(B[m]@v)/1e4) for i,(k,v) in impacts.items() if k==m],.05*B[m].sum()/1e4)
    # sum of six smallest path gains = max_t 6*t - sum(max(t-gain,0))
    threshold=variable()
    slack=[]
    for path in paths:
        s=variable(0)
        slack.append(s)
        constraint([(threshold,1),(s,-1)]+[(i,-float(path[m]@v)) for i,(m,v) in impacts.items()],0)
    constraint([(obj,1),(threshold,-1)]+[(s,1/6) for s in slack],0)
A=coo_matrix((vv,(ii,jj)),shape=(len(rhs),len(lb))).tocsr()
cost=np.zeros(len(lb))
cost[obj]=-1
res=milp(cost,integrality=integer,bounds=Bounds(lb,ub),constraints=LinearConstraint(A,-np.inf,rhs),
         options={'mip_rel_gap':.003,'node_limit':1000})
if res.x is None or not np.isfinite(res.mip_dual_bound):
    raise ValueError(res.message)
upper=-res.mip_dual_bound*1e4
# Feasible discrete incumbent, repaired by one-unit coordinate ascent
unit=np.array([1,1,1,.01,1])
candidate=np.array([[res.x[alloc[m,j]]*hi[j] for j in range(5)] for m in range(5)])
candidate=np.round(candidate/unit)*unit
for j in [0,3]:
    candidate[candidate[:,j].argmax(),j]-=max(0,round(candidate[:,j].sum()-ref[:,j].sum(),2))
candidate[:,2]=np.minimum(candidate[:,2],np.floor(cap*candidate[:,4]+1e-8))
def feasible(x):
    if (x<lo-1e-6).any() or (x>hi+1e-6).any() or (x[:,2]>cap*x[:,4]+1e-6).any(): return -np.inf
    if (x.sum(0)[[0,3]]>ref.sum(0)[[0,3]]+1e-6).any(): return -np.inf
    return score(x,repair=True)
x=candidate.copy()
best=feasible(x)
for step in [1000,500,200,100,50,20,10,5,2,1]:
    for _ in range(40):
        last=best
        for j in range(5):
            for m in range(5):
                for k in (range(6) if j in [0,3] else [5]):
                    for sign in [-1,1]:
                        trial=x.copy()
                        change=sign*step*(1 if j==3 and step>1 else unit[j])
                        trial[m,j]+=change
                        if k<5: trial[k,j]-=change
                        s=feasible(trial)
                        if s>best+1e-6: best,x=s,trial
        if best<=last+1e-6: break
if feasible(x)<score(chosen) or not np.isfinite(score(x)):
    x=chosen.copy()
assert upper>=score(x)-1e-4
out=pd.read_csv('allocation/reference.csv')
out[X]=np.round(x,2)
best=score(out[X].values)
out.to_csv('tail_candidate.csv',index=False)
result=dict(F95=score(chosen),candidate=best,upper=upper,gap=(upper-best)/upper,solver=res.message)
Path('bounds.json').write_text(json.dumps(result,indent=2))
print(result)

# Sensitivity to fitted coefficients, response attenuation and timing
jack=pd.read_csv('response/year_out.csv')
rows=[]
for name,plan in [('F95',chosen),('candidate',out[X].values)]:
    for j in range(2):
        specs={'fit':coef[j],'half':.5*coef[j],'no_staff':coef[j].copy(),'no_page':coef[j].copy()}
        specs['no_staff'][4]=0
        specs['no_page'][1]=0
        for year,g in jack[jack.lag==j].groupby('year'):
            specs[str(year)]=g.pivot(index='input',columns='category',values='beta').loc[X,C].values
        for key,b in specs.items():
            eff=np.expm1(np.log(plan/ref)[:5-j,:,None]*b).sum(1)
            gain=(paths[:,j:]*eff).sum((1,2))*10000
            minimum=((B[j:]*(1+eff)).sum(1)/B[j:].sum(1)).min()
            rows.append([name,j,key,gain.mean(),np.sort(gain)[:6].mean(),min(1,minimum) if j else minimum,(1+eff).min()])
pd.DataFrame(rows,columns='plan lag spec mean tail floor min_category_ratio'.split()).to_csv('bounds_stress.csv',index=False)
