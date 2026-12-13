import numpy as np
from itertools import product
GRID=list(product([0,.5,1],[0,10,30],[0,.25,.75],[0,10,40],[0,1]))

def gridfit(z):
    n=len(z)
    p,a,b,c,g=np.array(GRID).T[:,:,None,None]
    t=np.arange(n+5)
    x=np.column_stack([np.eye(12)[t%12],(t-n/2)/12,np.maximum(0,t-(n-36))/12])
    X=x[:n]
    P=np.zeros((len(GRID),14,14))
    P[:,:12,:12]=b*(np.eye(12)-1/12)
    P[:,12,12]=a.ravel()
    P[:,13,13]=np.where(c.ravel(),c.ravel(),1e9)
    level=z.mean(0)
    y=np.where(p==0,z-level,np.expm1((z-level)*p)/np.maximum(p,.01))
    w=np.ones((len(GRID),n,1))
    for _ in range(10):
        coef=np.linalg.solve(X.T@(w*X)+P,X.T@(w*y))
        r=y-X@coef
        r-=np.median(r,1,keepdims=True)
        s=np.median(r/(1.4826*np.median(abs(r),1,keepdims=True)+1e-8),2,keepdims=True)
        w=np.where(g,1/(1+(s/2)**4),np.maximum(0,1-(s/4)**2)**2)
    v=x[n:]@coef
    return np.exp(level+np.where(p==0,v,np.log1p(np.maximum(-.95,p*v))/np.maximum(p,.01)))

def alternatives(z,x,raw,trend):
    n=len(z)
    t=np.arange(n+5)
    D=np.column_stack([np.eye(12)[t%12],t/12])
    u=np.log(x)
    residual=u-D[:n]@np.linalg.lstsq(D[:n],u,rcond=None)[0]
    # Forecast input with median deviations from calendar trend, then regress sales.
    uf=D[n:]@np.linalg.lstsq(D[:n],u,rcond=None)[0]+np.array([np.median(residual[k%12::12],0) for k in t[n:]])
    X=np.column_stack([D,np.vstack([u,uf])])
    out={'two_stage':np.exp(X[n:]@np.linalg.lstsq(X[:n],z,rcond=None)[0])}
    # Kernel ridge regression of residuals on the two most recent residual vectors.
    r=np.clip(raw/np.maximum(.01,raw.std(0)),-2,2)
    f=np.column_stack([r[1:],r[:-1]])
    K=np.exp(-((f[:,None]-f)**2).sum(2)/12)
    out['kernel']=np.exp(trend+np.array([K[-1,:-h]@np.linalg.solve(K[:-h,:-h]+3*np.eye(len(f)-h),raw[h+1:]) for h in range(1,6)]))
    # Median of same-month sales after removal of a robust year-on-year drift.
    drift=np.median(z[12:]-z[:-12],0)
    out['median']=np.exp(np.array([np.median(z[k%12::12]+drift*((k-t[:n][k%12::12])/12)[:,None],0) for k in t[n:]]))
    # Robust growth model with a fixed seasonal pattern on a relative scale.
    for prior in [0,1,3]:
        slope=np.median([(np.median(z[i+12*j:n]-z[i:n-12*j],0)/j) for i in [0] for j in range(1,n//12)],0)
        u=z-t[:n,None]*slope/12
        for _ in range(6):
            season=np.array([np.median(u[k::12],0) for k in range(12)])
            r=u-season[t[:n]%12]
            s=np.median(r/(np.median(abs(r),0)+1e-7),1)
            w=1/(1+(s/3)**4)
            season=np.array([np.average(u[k::12],0,weights=w[k::12]) for k in range(12)])
            level=z-season[t[:n]%12]
            v=np.average(t[:n],weights=w)
            slope=12*np.sum((w*(t[:n]-v))[:,None]*level,0)/(np.sum(w*(t[:n]-v)**2)+prior*n*12)
            u=z-t[:n,None]*slope/12
        out['growth'+str(prior)]=np.exp(season[t[n:]%12]+t[n:,None]*slope/12)
    return out
