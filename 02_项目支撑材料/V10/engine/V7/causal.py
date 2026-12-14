from common import *

# Year-on-year changes with trailing controls and placebo leads.
dx = np.log(hist[12:]/hist[:-12])
rows = []
for c,y in zip(C,sales.T):
    dy = np.log(y[12:]/y[:-12])
    controls = np.column_stack([np.ones(len(dx)-2),np.arange(len(dx)-2),dy[:-2],dx[:-2]])
    for label,x in [('current',np.column_stack([controls,dx[1:-1]])),
                    ('lead',np.column_stack([controls,dx[1:-1],dx[2:]]))]:
        v = dy[1:-1]
        inv = np.linalg.inv(x.T@x)
        beta = inv@x.T@v
        resid = v-x@beta
        df = len(x)-x.shape[1]
        z = x*resid[:,None]
        meat = z.T@z
        for lag in range(1,13):
            cross = z[lag:].T@z[:-lag]
            meat += (1-lag/13)*(cross+cross.T)
        se = np.sqrt(np.diag(inv@meat@inv)*len(x)/df)
        f2 = beta**2/(np.diag(inv)*(resid@resid))
        rv = (np.sqrt(f2**2+4*f2)-f2)/2
        jack = np.array([np.linalg.lstsq(x[mask],v[mask],rcond=None)[0]
                         for year in np.unique(np.arange(13,114)//12)
                         for mask in [np.arange(13,114)//12!=year]])
        for j,key in enumerate(X,-5):
            rows.append([c,key,label,beta[j],beta[j]-1.96*se[j],beta[j]+1.96*se[j],
                         rv[j],jack[:,j].min(),jack[:,j].max()])
save(rows,'category input test estimate lo hi RV jack_min jack_max','causal')

# Strength of omitted confounding needed to change the sign, in OLS geometry.
from experiment import assign,estimate
table = pd.read_csv(out/'causal.csv')
report = []
for r in table.query("test=='current'").itertuples():
    lead = table.query("category==@r.category and input==@r.input and test=='lead'").iloc[0]
    scale = abs(r.estimate)*np.sqrt(1-r.RV)/r.RV if r.RV>0 else np.inf
    for strength in [.05,.1,.2,.3,.5]:
        bias = scale*strength/np.sqrt(1-strength)
        lower,upper = r.estimate-bias,r.estimate+bias
        stable = lower*upper>0 and r.lo*r.hi>0 and r.jack_min*r.jack_max>0 and lead.lo*lead.hi<=0
        report.append([r.category,r.input,strength,lower,upper,stable])
save(report,'category input partial_R2 lower upper sign_screen','confounding')
# Synthetic software check only. No treatment effect is inferred from contest data.
roster = pd.DataFrame(dict(household=np.arange(120),stratum=np.arange(120)%3))
allocation = assign(roster,612)
obs = allocation.assign(margin30=2*allocation.extra_mail+allocation.stratum)
assert estimate(allocation,obs)['ITT']==2
try:
    estimate(allocation,obs.iloc[1:])
except ValueError:
    pass
else:
    raise AssertionError('Attrition test failed')
from scipy.stats import norm
save([[d,int(np.ceil(2*((norm.ppf(.975)+norm.ppf(.8))/d)**2))] for d in [.1,.2,.3,.5]],
     'standardized_effect households_per_arm','trial_power')
