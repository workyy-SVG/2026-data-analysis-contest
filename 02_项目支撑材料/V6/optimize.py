from common import *
out = root/'results'
out.mkdir(exist_ok=True)

from scipy.optimize import milp,LinearConstraint,Bounds

ref = pd.read_csv(src/'reference.csv')[X].values
old = pd.read_csv(next(src.glob('附件7*')))[X].values
pred = np.load(root/'results'/'forecast.npy')
resp = pd.read_csv(src/'response.csv')
beta = [resp[resp.spec==s].pivot(index='input',columns='category',values='estimate').loc[X,C].values for s in ['current','lag1']]
anchor = np.median([hist[-12*k:-12*k+5] for k in (1,2,3)],axis=0)
base = pred[-1]*np.exp(np.log(ref/anchor)@beta[0])
ratios = actual[o]/pred[o]
shock = base.copy()
shock[1] *= [.2,.6,.5]
paths = np.concatenate([base*ratios/ratios.mean(0),shock[None]])
lo,hi = hist.min(0),hist.max(0)
# One binary per admissible monthly resource level.
options = [pd.read_csv(root/'frozen'/(k+'.csv'))[X].values for k in ['safe','growth','balanced','menu1','menu2','menu3','menu4','menu5']]
levels = []
for h,j in np.ndindex(5,5):
    menu = [p[h,j] for p in options]+[ref[h,j],old[h,j]]
    for value in sorted(set(menu)):
        if .01 <= (value-lo[j])/(hi[j]-lo[j]) <= .99 and value<=[hi[0],hi[1],56,hi[3],60][j]:
            levels.append((h,j,value))
save(levels,'month_index resource_index value','levels')
L = len(levels)
values = np.zeros((5,5,L))
one = np.zeros_like(values)
for i,(h,j,a) in enumerate(levels):
    values[h,j,i] = a
    one[h,j,i] = 1
cap = (hist[:,2]/hist[:,4]).max()
def constraint(A,l,u):
    return LinearConstraint(np.column_stack([A,np.zeros(len(A))]),l,u)
cost = values.sum(0)
limits = old.sum(0)
limits[[0,3]] = ref.sum(0)[[0,3]]
cons = [constraint(one.reshape(25,L),1,1),constraint(cost,-np.inf,limits),
        constraint(values[:,2]-cap*values[:,4],-np.inf,0)]
def impacts(plan,lag,drop):
    change = np.expm1(np.log(plan/ref)[:,:,None]*beta[lag])
    if drop<5:
        change[:,drop] = 0
    return np.roll(change.sum(1),lag,axis=0)*((np.arange(5)>=lag)[:,None])
scenarios,floors = [],[]
for lag in [0,1]:
    for drop in range(6):
        d = np.zeros((5,3,L))
        for i,(h,j,a) in enumerate(levels):
            if h+lag<5 and j!=drop:
                d[h+lag,:,i] = (a/ref[h,j])**beta[lag][j]-1
        scenarios.append(np.einsum('shc,hci->si',paths,d))
        floors.append(np.einsum('hc,hci->hi',base,d)/base.sum(1)[:,None])
A,F = np.vstack(scenarios),np.vstack(floors)
mean = A.mean(0)
mass = .05*len(A)
def tailcut(gains):
    order = np.argsort(gains)
    w = np.zeros(len(A))
    w[order[:int(mass)]] = 1
    w[order[int(mass)]] = mass-int(mass)
    return w/mass
def validate(plan):
    gains,mins = [],[]
    for lag in [0,1]:
        for drop in range(6):
            delta = impacts(plan,lag,drop)
            gains.extend((paths*delta).sum((1,2)))
            mins.extend((base*delta).sum(1)/base.sum(1))
    g = np.array(gains)
    return g,1+min(mins)
def check_plan(plan):
    assert (plan.sum(0)<=limits+1e-6).all()
    assert (plan[:,2]<=cap*plan[:,4]+1e-7).all()
    assert ((plan-lo)/(hi-lo)>=.01-1e-8).all() and ((hi-plan)/(hi-lo)>=.01-1e-8).all()
    assert (plan[:,[0,1,2,4]]%1==0).all()

rev=[]
reverse_paths=[]
for lag in (0,1):
    d=np.zeros((5,3,L))
    for i,(h,j,a) in enumerate(levels):
        if h+lag<5:
            d[h+lag,:,i]=(a/ref[h,j])**(-beta[lag][j])-1
    reverse_paths.append(np.einsum('shc,hci->si',paths,d))
    rev.extend(np.einsum('hc,hci->hi',base,d)/base.sum(1)[:,None])
R=np.array(rev)

if __name__=='__main__':
    trace,rows,stress = [],[],[]
    for label,risk in [('safe',.95),('balanced',.65),('growth',.15)]:
        # Hypograph of lower-tail mean, separated by sorting realized gains.
        prior = pd.read_csv(root/'frozen'/'policies.csv').set_index('plan').loc[label]
        adverse = pd.read_csv(root/'frozen'/'adverse.csv')
        guards = [constraint(mean[None],prior['mean'],np.inf),
                  constraint(F,prior.floor-1-1e-10,np.inf),constraint(R,-.04,np.inf)]
        for lag,loss in enumerate(reverse_paths):
            limit = adverse[(adverse.plan==label)&(adverse.lag==lag)&(adverse.response=='reverse')].iloc[0]
            guards += [constraint(loss,limit.minimum,np.inf),constraint(loss.mean(0)[None],limit['mean'],np.inf)]
        cuts = [LinearConstraint(np.r_[-mean,1],-np.inf,0)]
        # Warm start with feasible plans from the broad menu search.
        for option in options:
            seed_gains,_ = validate(option)
            slope = tailcut(seed_gains)@A
            cuts.append(LinearConstraint(np.r_[-slope,1],-np.inf,0))
            guards.append(constraint(slope[None],prior['tail'],np.inf))
        seed = options[{'safe':6,'balanced':5,'growth':7}[label]]
        best = np.array([float(seed[h,j]==a) for h,j,a in levels])
        np.testing.assert_allclose(values@best,seed)
        for guard in cons+guards:
            lhs = guard.A@np.r_[best,0]
            assert (lhs>=guard.lb-1e-6).all() and (lhs<=guard.ub+1e-6).all()
        gains = A@best
        assert tailcut(gains)@gains>=prior['tail']-1e-6
        lb,ub = (1-risk)*gains.mean()+risk*(tailcut(gains)@gains),np.inf
        for it in range(100):
            res = milp(-np.r_[(1-risk)*mean,risk],integrality=np.r_[np.ones(L),0],
                       bounds=Bounds(np.r_[np.zeros(L),-np.inf],np.r_[np.ones(L),np.inf]),
                       constraints=cons+guards+cuts,
                       options={'mip_rel_gap':.0001,'time_limit':120})
            assert res.x is not None,res.message
            x = np.rint(res.x[:-1])
            g = A@x
            cut = tailcut(g)@A
            obj = (1-risk)*g.mean()+risk*(cut@x)
            if obj>lb and cut@x >= prior["tail"]-1e-6:
                lb,best = obj,x
            ub = min(ub,-res.mip_dual_bound)
            gap = max(0,ub-lb)/max(1,abs(lb)) if np.isfinite(lb) else np.inf
            trace.append([label,it,lb,ub,gap,res.mip_node_count])
            print(label,it,lb,ub,g.mean(),cut@x,flush=True)
            if gap<=.001:
                break
            guards.append(constraint(cut[None],prior['tail'],np.inf))
            cuts.append(LinearConstraint(np.r_[-cut,1],-np.inf,0))
        plan = values@best
        check_plan(plan)
        g,floor = validate(plan)
        np.testing.assert_allclose(g,A@best,atol=1e-6)
        assert floor>=.96-1e-7 and gap<=.001
        print(label,it,g.mean(),tailcut(g)@g,floor,gap,flush=True)
        rows.append([label,risk,g.mean(),tailcut(g)@g,floor,lb,ub,gap])
        doc = dates.copy()
        doc[X] = plan
        for c in ['mail','phone','page','service']:
            doc[c] = doc[c].astype(int)
        doc.to_csv(out/(label+'.csv'),index=False)
        if label=='balanced':
            submit(7,doc)
    for label,plan in [('V5',old)]+[(k,pd.read_csv(out/(k+'.csv'))[X].values) for k in ['safe','balanced','growth']]:
        g,floor = validate(plan)
        for i,z in enumerate(g.reshape(12,-1)):
            stress.append([label,i//6,(X+['full'])[i%6],z.mean(),z.min(),z[-1],floor])
        if label=='V5':
            rows.append([label,np.nan,g.mean(),tailcut(g)@g,floor,np.nan,np.nan,np.nan])
    save(stress,'plan lag disabled mean minimum September floor','stress')
    save(rows,'plan risk mean tail floor incumbent bound gap','policies')
    save(trace,'plan iteration incumbent bound gap nodes','trace')
