"""Log-scale forecasts. Each fit receives only the observed prefix."""
import numpy as np
from numpy.linalg import solve

def calendar(n):
    t=np.arange(n+5)
    return np.c_[np.eye(12)[t%12],(t-(n-1)/2)/12]

def regression(d,z,w,pen=0):
    a=d[:len(z)]
    return solve(a.T@(w[:,None]*a)+pen,a.T@(w[:,None]*z))

def robust(d,z):
    w=np.ones(len(z))
    for _ in range(10):
        b=regression(d,z,w)
        r=z-d[:len(z)]@b
        r-=np.median(r,axis=0)
        scale=np.maximum(1e-7,1.4826*np.median(abs(r),axis=0))
        w=np.maximum(0,1-(np.median(r/scale,axis=1)/4)**2)**2
    return np.maximum(.001,w)

def model(z,u):
    n=len(z)
    d=calendar(n)
    w=robust(d,z)
    x=d[:n]
    g=np.c_[np.ones(n+5),d[:,-1],d[:,11]]
    b=regression(d,z,w)
    dx=u-x@regression(d,u,w)
    beta=regression(dx,z-x@b,w,.02*np.eye(5))
    ad=regression(dx[:,[0,1,3]],z-x@b,w,.02*np.eye(3))[2]
    adjust=(g@regression(g,u,w)-d@regression(d,u,w))[:,3,None]*ad
    out={'media':(d@b+adjust)[n:]}
    for key,idx in [('ad',[3]),('inputs',[0,1,2,3,4])]:
        cleaned=z-(u-g[:n]@regression(g,u,w))[:,idx]@beta[idx]
        for penalty in [1,3,8]:
            # Empirical Gaussian prior for each monthly deviation around the calendar mean.
            P=np.zeros((13,13))
            P[:12,:12]=np.eye(12)-1/12
            init=regression(d,cleaned,w)
            mu=np.median(init[:12],axis=0)
            delta=init[:12]-mu
            estimates=[]
            for i in range(3):
                v=np.ones(13)
                v[:12]=penalty/(1+(delta[:,i]/.12)**4)
                estimates.append(d[n:]@regression(d,cleaned[:,i:i+1],w,P.T@np.diag(v)@P))
            out[key+str(penalty)]=np.hstack(estimates)
    delta=(g@regression(g,u,w)-d@regression(d,u,w))[n:]
    for key,ids in [("mail",[0]),("pages",[1]),("phone",[2]),("staff",[4]),("capacity",[2,4]),("both",[0,1]),("everything",[0,1,2,4])]:
        out[key]=out["media"]+delta[:,ids]@beta[ids]
    for c in [2,3,5,8]:
        wc=1/(1+(np.median(abs(z-x@b),axis=1)/(.05*c))**2)
        out["t"+str(c)]=d[n:]@regression(d,z,wc)+adjust[n:]
    service=np.exp(u[:,4:5])
    for k,G in [("linear",g),("simple",g[:,:2])]:
        future=np.log(np.maximum(1,G[n:]@regression(G,service,w)))
        out[k]=out["media"]+(future-d[n:]@regression(d,u[:,4:5],w))@beta[4:5]
    out["flat"]=d[n:]@b+(np.mean(u[:,3])+.15*d[n:,11,None]-d[n:]@regression(d,u[:,3:4],w))*ad
    out["combo"]=out["flat"]+out["linear"]-out["media"]
    peak=g[:,[0,2]]
    for mode,G in [("peak",peak),("constant",peak[:,:1])]:
        adj=(G[n:]@regression(G,u[:,3:4],w)-d[n:]@regression(d,u[:,3:4],w))*ad
        out[mode]=d[n:]@b+adj
        out[mode+"raw"]=out[mode]+out["linear"]-out["media"]
        out[mode+"staff"]=out[mode]+out["staff"]-out["media"]
    out["anchored"]=out["peakraw"]+.5*(out["staff"]-out["linear"])
    return out


def dynamic(residual,q,df=None):
    """Kalman local linear trend with damped growth. Optional t innovation reweighting."""
    result=[]
    F=np.array([[1,.8],[0,.8]])
    for series in residual.T:
        var=max(.001,(1.4826*np.median(abs(series)))**2)
        m=np.zeros(2)
        P=np.eye(2)*var
        for obs in series:
            m=F@m
            P=F@P@F.T+np.diag([q,q/100])*var
            err=obs-m[0]
            wt=1 if df is None else (df+1)/(df+err**2/(P[0,0]+var))
            gain=P[:,0]/(P[0,0]+var/wt)
            m+=gain*err
            P-=np.outer(gain,P[0])
        result.append([np.linalg.matrix_power(F,h)[0]@m for h in range(1,6)])
    return np.array(result).T


def hierarchy(d,z,df=5):
    """Shared calendar effects + deviations with Gaussian priors, t IRLS posterior mode."""
    n=len(z)
    common=np.tile(d,(3,1))
    interactions=np.kron(np.eye(3),d)
    D=np.c_[common,interactions]
    used=np.tile(np.arange(n+5)<n,3)
    x=D[used]
    center=z.mean(0)
    v=(z-center).T.flatten()
    scale=np.tile([.22]*12+[.06],4)
    scale[13:]=np.tile([.17]*12+[.05],3)
    sigma=np.repeat(np.maximum(.06,np.median(abs(z-d[:n]@regression(d,z,np.ones(n))),axis=0)*1.4826),n)
    wt=np.ones(len(x))
    for _ in range(15):
        coef=solve(x.T@(x*(wt/sigma**2)[:,None])+np.diag(1/scale**2),x.T@(v*wt/sigma**2))
        wt=(df+1)/(df+((v-x@coef)/sigma)**2)
    return (D[~used]@coef).reshape(3,5).T+center


def extras(z,u,trees=True):
    from vmdpy import VMD
    from hmmlearn.hmm import GaussianHMM
    import logging
    logging.getLogger('hmmlearn.base').setLevel(logging.ERROR)
    out=model(z,u)
    n=len(z)
    d=calendar(n)
    base=d@regression(d,z,robust(d,z))
    r=z-base[:n]
    trend=out['anchored']
    for q in [.001,.01,.05]:
        out[f'kalman{q}']=trend+dynamic(r,q)
        out[f'tfilter{q}']=trend+dynamic(r,q,4)
    out['hierarchy']=hierarchy(d,z)+trend-base[n:]
    # Seasonal Gaussian process and smooth low frequency covariance
    delta=np.subtract.outer(np.arange(n+5),np.arange(n+5))
    K=.12*np.exp(-2*np.sin(np.pi*delta/12)**2/.16)+.15*np.exp(-.5*(delta/15)**2)
    out['GP']=trend+K[n:,:n]@solve(K[:n,:n]+np.eye(n),np.clip(r,-.25,.25))
    factor=np.median(r,axis=1)[:,None]
    hmm=GaussianHMM(2,covariance_type='diag',n_iter=50,random_state=41,tol=.00001).fit(factor)
    prob=hmm.predict_proba(factor)[-1]
    out['markov']=trend+np.array([prob@np.linalg.matrix_power(hmm.transmat_,h)@hmm.means_ for h in range(1,6)])
    # VMD on an even-length prefix preserving last observation. AR(2) extrapolation.
    signals=[]
    for series in r.T:
        modes,_,_=VMD(np.clip(series[n%2:],-.35,.35),1000,0,3,0,1,1e-6)
        future=[]
        for seq in modes:
            a=np.column_stack((seq[1:-1],seq[:-2]))
            coef=solve(a.T@a+.02*np.eye(2),a.T@seq[2:])
            lag=list(seq[-2:])
            for _ in range(5):
                lag.append(coef@lag[:-3:-1])
            future.append(lag[-5:])
        signals.append(np.sum(future,axis=0))
    out['VMD']=trend+np.array(signals).T
    if trees:
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor
        learners={'cat':CatBoostRegressor(iterations=36,depth=3,learning_rate=.05,random_seed=42,thread_count=1,verbose=False,allow_writing_files=False),
                  'lgb':LGBMRegressor(n_estimators=36,max_depth=3,num_leaves=6,min_child_samples=35,learning_rate=.05,random_state=42,n_jobs=1,verbosity=-1),
                  'xgb':XGBRegressor(n_estimators=36,max_depth=3,learning_rate=.05,min_child_weight=30,n_jobs=1,random_state=42)}
        # Pool categories and horizons in a single fit; future marketing is never passed.
        j,h,c=np.indices((n-12,5,3)).reshape(3,-1)
        j+=12
        h+=1
        f=np.c_[np.eye(3)[c],h,np.sin((j+h)*np.pi/6),np.cos((j+h)*np.pi/6),
                r[j,c],r[j-1,c],r[j+h-12,c],r[j].mean(1),u[j]-u[j-12]]
        ok=j+h<n
        for k,learner in learners.items():
            learner.fit(f[ok],np.clip(r[(j+h)[ok],c[ok]],-.25,.25))
            out[k]=trend+learner.predict(f[j==n-1]).reshape(5,3)
    return out
