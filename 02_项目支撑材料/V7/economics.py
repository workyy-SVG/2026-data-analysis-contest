"""Sales-equivalent unit costs. All means use the same 624 paths as the risk model."""
from optimize import *
from itertools import product

def write_plan(name,plan):
    d=dates.copy()
    d[X]=plan
    for c in ['mail','phone','page','service']:
        d[c]=d[c].astype(int)
    d.to_csv(out/(name+'.csv'),index=False,float_format='%.2f',encoding='utf-8-sig')

def menus(j,single=False):
    opts=[set(values[h,j,one[h,j]>0]) for h in range(5)]
    if single:
        for h in range(5):
            opts[h].add(ref[h,j])
    z=np.array(list(product(*[sorted(t) for t in opts])))
    z=z[z.sum(1)<=limits[j]+1e-7]
    if j==2:
        z=z[(z<=cap*ref[:,4]+1e-8).all(1)]
    if j==4:
        z=z[(z*cap>=ref[:,2]-1e-8).all(1)]
    # Dropout of this channel in one of six specifications sets its effect to zero.
    effects=np.zeros((len(z),5))
    for lag,b in enumerate(beta):
        diff=np.expm1(np.log(z/ref[:,j])[:,:,None]*b[j])
        effects[:,lag:]+=5/12*(diff[:,:5-lag]*paths.mean(0)[lag:]).sum(2)
    return z,effects

def index(plan):
    return np.array([float(plan[h,j]==a) for h,j,a in levels])

# Verify separability of the expected-sales model, including capacity.
assert all(max(v for t,k,v in levels if t==h and k==2)<=cap*min(v for t,k,v in levels if t==h and k==4) for h in range(5))
nominal=ref.copy()
costs,single,marginal,frontier=[],[],[],[]
for j,key in enumerate(X):
    z,e=menus(j)
    gain=e.sum(1)
    k=gain.argmax()
    nominal[:,j]=z[k]
    units=z.sum(1)
    less=units<units[k]-1e-7
    price=np.min((gain[k]-gain[less])/(units[k]-units[less])) if less.any() else np.inf
    costs.append(['expected',key,0,price,'exact' if less.any() else 'no cheaper plan'])
    if np.isfinite(price):
        assert np.max(gain-price*units)<=gain[k]-price*units[k]+1e-5
        assert np.max(gain-(price+1e-4)*units)>gain[k]-(price+1e-4)*units[k]+1e-8
    for factor in [0,.5,1,1.05,1.5,2]:
        c=price*factor if np.isfinite(price) else factor
        best=(gain-c*units).argmax()
        frontier.append([key,c,units[best],gain[best],gain[best]-c*(units[best]-ref[:,j].sum())])
    for h in range(5):
        for step in [-1,1]:
            candidates=np.flatnonzero((z[:,h]-z[k,h])*step>1e-7)
            if candidates.size:
                v=z[candidates,h].min() if step>0 else z[candidates,h].max()
                u=z[k].copy()
                u[h]=v
                feasible=u.sum()<=limits[j]+1e-7
                temp=ref.copy()
                temp[:,j]=u
                delta=validate(temp)[0].mean()-gain[k]
                marginal.append([key,h+8,z[k,h],v,delta,delta/(v-z[k,h]),feasible])
    z,e=menus(j,True)
    plan=ref.copy()
    plan[:,j]=z[e.sum(1).argmax()]
    g,f=validate(plan)
    np.testing.assert_allclose(g.mean(),e.sum(1).max(),atol=1e-6)
    assert g.mean()>=-1e-6 and np.all(plan.sum(0)[[0,3]]<=limits[[0,3]]+1e-6)
    write_plan('only_'+key,plan)
    single.append([key,g.mean(),100*g.mean()/paths.sum((1,2)).mean(),tailcut(g)@g,g.min(),f])
save(sorted(single,key=lambda a:-a[1]),'resource gain percent tail worst floor','single')
save(marginal,'resource month from_level to_level delta_sales per_unit budget_ok','marginal')
save(frontier,'resource price units gain net_gain','cost_sweep')
check_plan(nominal)
write_plan('expected',nominal)
res=milp(-np.r_[mean,0],integrality=np.ones(L+1),bounds=Bounds(0,1),constraints=cons,options={'mip_rel_gap':0})
assert res.success
np.testing.assert_allclose(-res.fun,validate(nominal)[0].mean(),atol=1e-5)
monthly,compare=[],[]
for name in ['expected','safe','balanced','growth']:
    plan=pd.read_csv(out/(name+'.csv'))[X].values
    g,f=validate(plan)
    compare.append([name,g.mean(),tailcut(g)@g,g.min(),f])
    contributions=np.zeros((5,5))
    for lag,b in enumerate(beta):
        v=np.expm1(np.log(plan/ref)[:,:,None]*b)
        contributions[lag:]+=5/12*(v[:5-lag]*paths.mean(0)[lag:,None,:]).sum(2)
    np.testing.assert_allclose(contributions.sum(),g.mean())
    for h in range(5):
        start=paths.mean(0)[h].sum()
        diff=contributions[h].sum()
        monthly.append([name,8+h,start,start+diff,diff,100*diff/start,*ref[h],*plan[h],*contributions[h]])
save(monthly,'plan month baseline sales gain pct '+' '.join(prefix+k for prefix in ['old_','new_','gain_'] for k in X),'monthly')
save(compare,'plan mean tail worst floor','tradeoff')
save(costs,'objective resource lower upper status','costs_expected')
print(pd.read_csv(out/'single.csv'))
print(pd.read_csv(out/'costs_expected.csv'))

# Parametric MILP for the submitted risk objective. An exact fractional
# separation test identifies the first cheaper plan to tie the incumbent.
target=pd.read_csv(out/'balanced.csv')[X].values
x0=index(target)
risk=.65
def objective(x):
    g=A@x
    return (1-risk)*g.mean()+risk*(tailcut(g)@g)
score=objective(x0)
guards,threshold=prior_limits('balanced')
def separate(x):
    slope=tailcut(A@x)@A
    guards.extend([LinearConstraint(np.r_[-slope,1],-np.inf,0),constraint(slope[None],threshold,np.inf)])
for name in ['expected','balanced','growth','safe']:
    separate(index(pd.read_csv(out/(name+'.csv'))[X].values))
cert=[]
for j,key in enumerate(X):
    u=cost[j]
    cheaper=constraint(u[None],-np.inf,u@x0-(.005 if j==3 else .5))
    price=None
    for it in range(100):
        # Start at minimum quantity to obtain a feasible upper threshold.
        direction=np.r_[-u,0] if price is None else np.r_[(1-risk)*mean-price*u,risk]
        result=milp(-direction,integrality=np.r_[np.ones(L),0],bounds=Bounds(np.r_[np.zeros(L),-np.inf],np.r_[np.ones(L),np.inf]),
                    constraints=cons+guards+[cheaper],options={'mip_rel_gap':0})
        if result.status==2 and price is None:
            price=np.inf
            break
        assert result.success,result.message
        x=np.rint(result.x[:-1])
        g=A@x
        tail=tailcut(g)@g
        if price is not None and -result.mip_dual_bound<=score-price*(u@x0)+1e-5:
            break
        separate(x)
        if tail<threshold-1e-6:
            continue
        p=(score-objective(x))/(u@(x0-x))
        assert p>=-1e-5
        if price is None or p<price:
            price=max(0,p)
            write_plan('tie_'+key,values@x)
    else:
        raise RuntimeError(key)
    print(key,price,it,flush=True)
    costs.append(['balanced',key,0,price,'exact' if np.isfinite(price) else 'no cheaper plan'])
save(costs,'objective resource lower upper status','costs')
