"""Exact finite grid mixed-sign stress constraints. Independent plan replay below."""
from common import *
# Add nearby admissible levels without changing the V7 reference grid.
path=root/"config"/"levels.csv"
grid=pd.read_csv(path)
center=pd.read_csv(out/"V7"/"balanced.csv")[X].values
extra=[]
for h,j in np.ndindex(5,5):
    for sign in [-1,1]:
        a=round(center[h,j]+sign*[120,2,1,500,1][j],2)
        if .01<=(a-hist[:,j].min())/np.ptp(hist[:,j])<=.99:
            extra.append([h,j,a])
pd.concat([grid,pd.DataFrame(extra,columns=grid.columns)]).drop_duplicates().to_csv(path,index=False)
from optimize import *
from itertools import product
signs=list(product([1,-1],repeat=5))
def stress(plan):
    for lag,b in enumerate(beta):
        change=np.log(plan/ref)[:,:,None]*b
        for s in signs:
            effect=np.expm1(change*np.array(s)[None,:,None]).sum(1)[:5-lag]
            ratio=1+(base[lag:]*effect).sum(1)/base[lag:].sum(1)
            yield lag,''.join('+' if t==1 else '-' for t in s),s.count(-1),8+lag+ratio.argmin(),ratio.min()
def solve(single,mixed,protect=False,price=None,cheaper=None):
    rows=[]
    bounds=[]
    for lag,b in enumerate(beta):
        for s in signs:
            d=np.zeros((5,L))
            for i,(h,j,a) in enumerate(levels):
                k=h+lag
                if k<5:
                    d[k,i]=base[k]@((a/ref[h,j])**(s[j]*b[j])-1)/base[k].sum()
            rows.extend(d)
            bounds.extend([ [summary[0][4] if protect else 1,single,max(mixed,summary[0][6]) if protect else mixed,max(mixed,summary[0][7]) if protect else mixed,mixed,summary[0][9] if protect else .96][s.count(-1)]-1]*5)
    cuts=[]
    for _ in range(40):
        objective=mean if price is None else mean-price
        result=milp(-objective,options={"time_limit":120,"mip_rel_gap":0},integrality=1,bounds=Bounds(0,1),
            constraints=[LinearConstraint(c.A[:,:L],c.lb,c.ub) for c in cons]+cuts+([] if cheaper is None else [cheaper])+
            [LinearConstraint(F,summary[0][3]-1 if protect else -.04,np.inf),LinearConstraint(rows,bounds,np.inf)])
        if result.status==2:
            return None
        assert result.success
        x=np.rint(result.x)
        gains=A@x
        if not protect or tailcut(gains)@gains>=summary[0][2]-1e-6:
            break
        cuts.append(LinearConstraint(tailcut(gains)@A,summary[0][2],np.inf))
    else:
        raise RuntimeError('CVaR cuts')
    print(single,mixed,result.message)
    if result.success:
        plan=values@np.rint(result.x)
        check_plan(plan)
        return plan
summary=[]
tests=[]
def evaluate(name,plan):
    g,floor=validate(plan)
    trials=list(stress(plan))
    tests.extend([[name,*row] for row in trials])
    summary.append([name,g.mean(),tailcut(g)@g,floor,*[min(t[-1] for t in trials if t[2]==k) for k in range(6)]])
for name in ['balanced','safe','growth','expected']:
    evaluate(name,pd.read_csv(out/'V7'/(name+'.csv'))[X].values)
for a,b in [(.95,.85)]:
    plan=solve(a,b)
    if plan is not None:
        evaluate('guard',plan)
        break
for limit in [.89]:
    alt=solve(limit,.83,True)
    if alt is not None:
        evaluate('protected',alt)
        if summary[-1][1]>=summary[0][1]:
            break
        summary.pop()
        del tests[-64:]
assert summary[-1][0]=="protected" and np.all(np.array(summary[-1][1:])>=np.array(summary[0][1:])-1e-6)
for name,z in [("guard",plan),("balanced",alt)]:
    doc=dates.copy()
    for j,c in enumerate(X):
        doc[c]=z[:,j] if j==3 else z[:,j].astype(int)
    doc.to_csv(out/(name+".csv"),index=False,float_format="%.2f")
submit(7,doc)
# Unit cost at first tie with a less resource-intensive plan.
# Re-optimise under the same protected feasible set for each price.
cost_rows=[]
target=summary[-1][1]
for j,key in enumerate(X):
    units=alt[:,j].sum()
    less=LinearConstraint(cost[j],-np.inf,units-(.005 if j==3 else .5))
    price=0.
    for iteration in range(30):
        challenger=solve(.89,.83,True,price*cost[j],less)
        if challenger is None:
            price=np.inf
            break
        saving=units-challenger[:,j].sum()
        loss=target-validate(challenger)[0].mean()
        assert saving>0 and loss>=-1e-5
        if abs(loss-price*saving)<1e-5:
            break
        price=loss/saving
    else:
        raise RuntimeError(key)
    cost_rows.append(['balanced',key,0,price,'finite grid' if np.isfinite(price) else 'no cheaper plan'])
    print(key,price,flush=True)
save(cost_rows,'objective resource lower upper status','costs_balanced')
save(summary,'plan mean tail floor normal one two three four five','frontier')
save(tests,'plan lag signs reversed month ratio','mixed')
print(pd.read_csv(out/'frontier.csv').to_string(index=False))
