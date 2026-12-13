"""Independent prefix retraining, robust seasonal trend plus forecast inputs."""
from common import *

def fit_prefix(y,x,idx,decay):
    n = len(y)
    t = np.arange(n+5)
    season = np.c_[np.eye(12)[t%12],(t-n)/12]
    smooth = np.c_[np.ones(n+5),season[:,-1],season[:,11]]
    def fit(design,target,w,lam=0):
        a = design[:n]
        return np.linalg.solve(a.T@(w[:,None]*a)+lam*np.eye(a.shape[1]),a.T@(w[:,None]*target))
    recency = np.exp((t[:n]-n)/decay)
    w = recency.copy()
    for _ in range(8):
        trend = season@fit(season,np.log(y),w)
        err = np.log(y)-trend[:n]
        scale = np.maximum(.03,np.median(abs(err),axis=0)*1.4826)
        w = recency/(1+(np.median(abs(err)/scale,axis=1)/2)**4)
    z = np.log(x[:,idx])
    history = season@fit(season,z,w)
    # Project ongoing resource trends and December effect without future spending.
    projected = smooth@fit(smooth,z,w)
    effect = fit(z-history[:n],err,w,.04)
    return np.exp((trend+(projected-history)@effect)[n:])

def main():
    p = np.load(out/'forecast.npy')
    scale = np.array([abs(sales[12:n]-sales[:n-12]).mean(0) for n in N])
    rows = []
    def assess(name,v):
        s = sm(actual,v)
        rows.append([name,(abs(actual-v)/scale[:,None])[o].mean(),s[o].mean(),
                     s[o[:,None]&(months==9)].mean(),s[o,:,2].mean(),s[o&(N>=96)].mean(),
                     s[o&(N%12==7)].mean(),s[o&(N%5==0)].mean(),*s[o].mean((0,1))])
    assess('original',p)
    assess('V4',cube('specialist'))
    for idx in [[3],[0,1,3],[0,1,2,3,4]]:
        for decay in [36,120,1e6]:
            v = np.array([fit_prefix(sales[:n],hist[:n],idx,decay) for n in N])
            for w in [.25,.5,1]:
                assess(f'{idx}_{decay}_{w}',v**w*p**(1-w))
    save(rows,'model MASE sMAPE Sep jewel recent July disjoint men women jewelry_check','refit')
    table = pd.read_csv(out/'refit.csv').drop(columns='jewelry_check')
    table['pass_all'] = (table.iloc[:,1:]<=table.iloc[0,1:].astype(float)+1e-10).all(axis=1)
    table.to_csv(out/'refit.csv',index=False)
    print(table.sort_values('sMAPE').head(5).to_string(index=False))
if __name__=='__main__':
    main()
