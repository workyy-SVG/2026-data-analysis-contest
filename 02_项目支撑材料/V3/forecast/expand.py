"""New forecasting families; every function receives only an observed prefix."""
import numpy as np
from numpy.linalg import solve,lstsq
def expanded(z,inputs,weights,preds,decomp,date):
    n=len(z)
    t=np.arange(n+5)
    m=t%12
    tt=(t-(n-1)/2)/12
    D=np.c_[np.eye(12)[m],tt]
    X=D[:n]
    w=np.maximum(.001,weights[:,None])
    u=np.log(inputs)
    def reg(d,y,weight=w,pen=0):
        x=d[:n]
        return solve(x.T@(x*weight)+pen,x.T@(y*weight))
    beta=reg(D,z)
    trend=D@beta
    r=z-trend[:n]
    clipped=np.clip(r,-.25,.25)
    out={}
    def put(k,a):
        out[k]=np.exp(a[-5:])
    # Fourier smoothing and locally varying growth
    for j in [2,4,5]:
        v=2*np.pi*t[:,None]*np.arange(1,j+1)/12
        A=np.column_stack([np.ones(n+5),tt,np.sin(v),np.cos(v),m==11])
        put('harmonic'+str(j),A@reg(A,z,pen=np.eye(A.shape[1])*.001))
    for years in [2,4]:
        v=w*2**((np.arange(n)[:,None]-n)/(12*years))
        put('recency'+str(years),D@reg(D,z,v))
    a=np.c_[D,tt**2]
    put('quadratic',a@reg(a,z,pen=np.diag([0]*13+[1000])))
    for j in [10,60]:
        a=np.c_[D,D[:,:12]*tt[:,None]]
        put('varying'+str(j),a@reg(a,z,pen=np.diag([0]*13+[j]*12)))
    # Shrink marketing seasonality towards a linear trend plus December pulse.
    # Learn partial response on calendar-adjusted deviations, not unseen inputs.
    G=np.c_[np.ones(n+5),tt,m==11]
    b=reg(D,u)
    dx=u-X@b
    A=solve(dx.T@(w*dx)+.08*np.eye(5),dx.T@(w*r))
    for label,g in [('plain',G[:,:2]),('peak',G),('pulse',np.c_[G,m<2,m==10])]:
        change=(g@reg(g,u)-D@b)[-5:]
        for k,ids in [('all',range(5)),('print',[3]),('page',[1]),('capacity',[2,4])]:
            put(label+'_'+k,trend[-5:]+change[:,ids]@A[list(ids)])
        if label=='peak':
            put('ref_weighted',trend)
            # Compare partial and univariate responses with less regularization.
            adj=change[:,3,None]
            for key,cols,pen in [('partial_ols',list(range(5)),0),('ad_only',[3],0),
                              ('media',[0,1,3],.02),('ad_ridge',[3],.15)]:
                z0=dx[:,cols]
                B=solve(z0.T@(w*z0)+pen*np.eye(len(cols)),z0.T@(w*r))
                put(key,trend[-5:]+adj*B[cols.index(3)])
                if key=='media':response=B[cols.index(3)]
            for j,i in np.ndindex(5,3):
                decomp.append([date,j+1,['men','women','jewel'][i],np.exp(trend[n+j,i]),
                 np.exp((D@b)[n+j,3]),np.exp((g@reg(g,u))[n+j,3]),response[i],out['media'][j,i]])
    # Joint shrinkage with input-specific seasonal uncertainty.
    for strength in [1,4,12]:
        mat=np.eye(12)-np.ones((12,12))/12
        pen=np.zeros((13,13));pen[:12,:12]=strength*mat
        put('shrunk_x'+str(strength),trend+D@(reg(D,u,pen=pen)-b)@A)
    # Multioutput direct residual forecasts. Calendar offsets and lags fixed before scoring.
    h=np.arange(1,6)
    f=np.c_[clipped[2:],clipped[1:-1],clipped[:-2],np.clip(dx[2:],-.3,.3)]
    f=(f-f.mean(0))/np.maximum(f.std(0),.01)
    rng=np.random.default_rng(20261212+n)
    err={k:[] for k in ['neighbors','direct_ridge','pcr','factor_ar','random_features','stumps','forest']}
    for j in h:
        x=f[:-j]
        y=clipped[2+j:]
        q=f[-1]
        near=np.argsort(((x-q)**2).sum(1))[:12]
        err['neighbors'].append(y[near].mean(0))
        err['direct_ridge'].append(q@solve(x.T@x+150*np.eye(x.shape[1]),x.T@y))
        U,S,V=np.linalg.svd(x,full_matrices=False)
        err['pcr'].append(((q@V[:3].T)/S[:3])@U[:,:3].T@y)
        err['factor_ar'].append((q@V[0])/S[0]*U[:,0]@y)
        a=np.tanh(f@rng.normal(size=(x.shape[1],48))*.25)
        err['random_features'].append(a[-1]@solve(a[:-j].T@a[:-j]+80*np.eye(48),a[:-j].T@y))
        masks=(x[:,:,None]<=np.quantile(x,[.25,.5,.75],axis=0).T).reshape(len(x),-1)
        test=(q[:,None]<=np.quantile(x,[.25,.5,.75],axis=0).T).ravel()
        Z=masks-masks.mean(0)
        sq=(Z**2).sum(0)+1e-6
        fit=np.zeros_like(y)
        score=0.
        for _ in range(18):
            c=Z.T@(y-fit)
            col=np.argmax((c*c).sum(1)/sq)
            step=.06*c[col]/sq[col]
            fit+=Z[:,col,None]*step
            score=score+(test[col]-masks[:,col].mean())*step
        err['stumps'].append(score)
        # Randomized depth-three partition trees, terminal mean for the target leaf
        pick=rng.integers(len(test),size=(80,3))
        ok=np.all(masks[:,pick]==test[pick],axis=2)
        err['forest'].append(((ok.T@y)/(ok.sum(0)[:,None]+4)).mean(0))
    for k,v in err.items():put(k,trend[-5:]+np.array(v))
    # Linear state space smoothing of seasonally adjusted log levels
    yy=z-beta[m[:n]]
    for proc in [.00001,.0005,.005]:
        state=np.vstack([yy[0],beta[-1]/12])
        P=np.eye(2)
        F=np.array([[1,1],[0,.98]])
        for k in range(n):
            state=F@state
            P=F@P@F.T+np.diag([.01,proc])
            gain=P[:,0]/(P[0,0]+1/w[k,0])
            state+=gain[:,None]*(yy[k]-state[0])
            P-=gain[:,None]*P[0]
        put('state'+str(proc),np.array([(np.linalg.matrix_power(F,j)@state)[0] for j in h])+beta[m[-5:]])
    # Seasonal autoregression, singular spectrum projection and robust bagging.
    for width in [12,24]:
        a=np.lib.stride_tricks.sliding_window_view(clipped,(width,3))[:,0].reshape(n-width+1,-1)
        v=[]
        for j in h:
            x=a[:-j]
            v.append(a[-1]@solve(x.T@x+2*np.eye(x.shape[1]),x.T@clipped[width+j-1:]))
        put('season_ar'+str(width),trend[-5:]+np.array(v))
    for rank in (3,7):
        forecast=[]
        for i in range(3):
            a=(trend[:n]+clipped)[:,i]-tt[:n]*beta[-1,i]
            Q=np.linalg.svd(np.lib.stride_tricks.sliding_window_view(a,24),full_matrices=False)[2][:rank]
            ar=Q[:,-1]@Q[:,:-1]/max(.05,1-Q[:,-1]@Q[:,-1])
            for _ in h:a=np.append(a,a[-23:]@ar)
            forecast.append(a[-5:]+tt[-5:]*beta[-1,i])
        put('ssa'+str(rank),np.array(forecast).T)
    bag=np.array([D[-5:]@reg(D,z,w*rng.exponential(size=(n,1))) for _ in range(60)])
    put('bayes_bag',np.median(bag,axis=0))
    # Decompose total sales and category shares.
    agg=np.log(np.exp(z).sum(1,keepdims=True))
    share=z-agg
    for k in [0,1,5]:
        pen=np.diag([k]*12+[0])
        sh=np.exp(D@reg(D,share-share.mean(0),pen=pen)+share.mean(0))
        out['share'+str(k)]=(np.exp(D@reg(D,agg))*sh/sh.sum(1,keepdims=True))[-5:]
    for k,keys in {'ml':['direct_ridge','neighbors','forest','stumps','random_features'],
                 'dynamic':['recency4','quadratic','state1e-05','varying60'],
                 'input':['peak_all','pulse_all','shrunk_x4'],
                 'shape':['harmonic5','varying60','share1','bayes_bag']}.items():
        out['mix_'+k]=np.mean([out[j] for j in keys]+[preds['nested']]*len(keys),0)
    return out

