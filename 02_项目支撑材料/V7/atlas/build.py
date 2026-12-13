"""V7 standalone visual supplement. Reads frozen outputs only."""
import sys
sys.dont_write_bytecode=True
import sys,json,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import gaussian_kde
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
here=Path(__file__).resolve().parent
root=here.parent
src=root/'results'
for row in (root/'release.sha256').read_text().splitlines():
    sha,name=row.split('  ',1)
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==sha,name
def read(k):return pd.read_csv(src/(k+'.csv'))
C=['men','women','jewel']
X=['mail','page','phone','print','service']
names=['男装','女装','珠宝']
labels=['邮寄','页数','电话','印刷','服务']
rng=np.random.default_rng(708)
data=pd.read_excel(next((root/'data').glob('附件1*')),sheet_name='MonthlyData').iloc[:115]
hist=data[X].values
y=data[C].values
p=np.load(src/'forecast.npy')
ref=read('reference')[X].values
resp=read('response/response')
beta=np.array([resp[resp.spec==s].pivot(index='input',columns='category',values='estimate').loc[X,C].values for s in ['current','lag1']])
anchor=np.median([hist[-12*k:-12*k+5] for k in (1,2,3)],0)
base=p[-1]*np.exp(np.log(ref/anchor)@beta[0])
actual=y[np.arange(60,111)[:,None]+np.arange(5)]
ratio=actual/p[24:75]
shock=base.copy()
shock[1]*=[.2,.6,.5]
paths=np.concatenate([base*ratio/ratio.mean(0),shock[None]])
plans=np.array([read(k)[X].values for k in ['safe','balanced','growth','expected']])
titles=['保守','平衡','进取','纯期望']
limits=pd.read_csv(root/'config/reference_policy.csv')[X].sum().values.copy()
limits[[0,3]]=ref.sum(0)[[0,3]]
cap=max(hist[:,2]/hist[:,4])
def evaluate(z):
    samples=[]
    for lag,b in enumerate(beta):
        t=np.expm1(np.log(z/ref)[:,:,None]*b)
        for j in range(6):
            change=t.sum(1)-(t[:,j] if j<5 else 0)
            samples.extend((paths[:,lag:]*change[:5-lag]).sum((1,2)))
    g=np.sort(samples)
    return [g.mean(),(g[:31].sum()+.2*g[31])/31.2,100*abs(z/ref-1).mean()]
# Recombine entire five-month schedules, respecting budgets and phone capacity.
options=[np.unique(plans[:,:,j],axis=0) for j in range(5)]
pool=np.array([np.array(z).T for z in itertools.product(*options) if (z[2]<=cap*z[4]).all()])
assert (pool.sum(1)<=limits+1e-6).all()
scores=np.array([evaluate(z) for z in pool])
metrics=np.array([evaluate(z) for z in plans])
np.testing.assert_allclose(metrics[:,:2],read('tradeoff').set_index('plan').loc[['safe','balanced','growth','expected'],['mean','tail']])
u=scores*[1,1,-1]
front=np.array([not np.any((u>=v).all(1)&(u>v).any(1)) for v in u])
tab=pd.DataFrame(scores,columns=['mean','tail','adjust_pct'])
tab['pareto']=front
for i in range(5):
    for j,key in enumerate(X):tab[f'{i+8}_{key}']=pool[:,i,j]
tab.to_csv(here/'candidates.csv',index=False)
oof=read('final_oof')
oof['t']=oof.n+oof.h-1
err=oof.groupby(['n','h']).sMAPE.mean().unstack().values
comp=read('component_oof')
series={k:g.groupby(['n','h']).sMAPE.mean().unstack().values for k,g in comp.groupby('model')}
series['V7']=err
# Native TreeSHAP contributions captured from the unmodified forecast routine.
from unittest.mock import patch
from lightgbm import LGBMRegressor
sys.path.insert(0,str(root/'raw'))
from models4 import extras
orig=LGBMRegressor.predict
contrib=[]
def capture(self,x,*args,**kw):
    pred=orig(self,x,*args,**kw)
    vals=orig(self,x,pred_contrib=True)
    np.testing.assert_allclose(vals.sum(1),pred,atol=1e-8)
    contrib.append(np.c_[vals,x])
    return pred
with patch.object(LGBMRegressor,'predict',capture):
    for i in range(60,111):
        pred=extras(np.log(y[:i]),np.log(hist[:i]))['lgb']
        d=comp[(comp.model=='lgb')&(comp.n==i)]
        np.testing.assert_allclose(np.exp(pred),d.pivot(index='h',columns='category',values='pred')[C],rtol=1e-6)
sh=np.vstack(contrib)
np.save(here/'tree.npy',sh)
print('verified',sh.shape,len(pool),front.sum(),flush=True)
ink,blue,mint,violet,red,gold='#102D4C','#235BF5','#00A58F','#8057E8','#F04D60','#F99D25'
pal=[blue,mint,violet,red]
ramp=LinearSegmentedColormap.from_list('marine',['#dcf6fd','#21c9bf','#2863ed','#733cd7','#ff5670'])
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelpad':10,'pdf.fonttype':42,'svg.fonttype':'path'})
pdf=PdfPages(here/'V7-Atlas.pdf')
pages=[]
def page(q,title,note,stat,rect=(.105,.16,.82,.57),three=False):
    global fig
    fig=plt.figure(figsize=(16,9),facecolor='#f6f9fe')
    fig.text(.06,.917,f'V7    /    零售经营研究      +      0{q}    '+['多源证据','销售预测','区间与冲击','资源配置'][q-1],color=blue,size=13,weight='bold')
    fig.text(.06,.827,title,size=29,weight='bold')
    fig.text(.94,.831,stat,ha='right',size=23,color=mint,weight='bold')
    fig.text(.06,.06,note,color='#425e7a',size=12)
    fig.text(.94,.06,f'{len(pages)+1:02d}   /   V7',ha='right',color=blue)
    pages.append(title)
    ax=fig.add_axes(rect,projection='3d' if three else None,facecolor='#f6f9fe')
    if not three:
        ax.tick_params(length=0,pad=8)
        ax.grid(axis='y',color='#dbe6f4')
        ax.set_axisbelow(True)
    else:
        ax.set_box_aspect((2.1,1.2,.76),zoom=1.12)
        ax.view_init(28,-60)
        ax.tick_params(labelsize=10)
        ax.zaxis.labelpad=13
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    return ax
def save(key):
    pdf.savefig(fig)
    for ext in ['svg','png']:fig.savefig(here/(key+'.'+ext),dpi=240)
    if key in ['terrain','frontier','response']:fig.savefig(here/(key+'-8K.png'),dpi=480)
    plt.close(fig)
    print(key,flush=True)
a=page(1,'客户反馈从哪些年份流向哪些品类？','清洗后每条反馈只计一次，带宽对应记录数。年份依据反馈月份划分。','404 条反馈',(.07,.15,.86,.59))
z=read('audit/clean')
counts=pd.crosstab((z.month.str[:4].astype(int)-1989)//2,z.category)[C].values
assert counts.sum()==404
a.set(xlim=(-.29,1.29),ylim=(465,-5))
a.axis('off')
right=np.r_[0,counts.sum(0).cumsum()[:-1]]+np.arange(3)*24
for j,v in enumerate(right):a.text(1.03,v+counts[:,j].sum()/2,f'{names[j]}   {counts[:,j].sum()}',va='center',color=pal[j],weight='bold')
l=0
for i,row in enumerate(counts):
    a.text(-.03,l+row.sum()/2,f'{1989+2*i}–{1990+2*i}    {row.sum()}',ha='right',va='center')
    for j,n in enumerate(row):
        r=right[j]
        a.add_patch(PathPatch(MPath([(0,l),(.46,l),(.54,r),(1,r),(1,r+n),(.54,r+n),(.46,l+n),(0,l+n),(0,l)],[1,4,4,4,2,4,4,4,79]),fc=pal[j],alpha=.55,ec='white',lw=.6))
        for x,y0 in [(0,l),(1,r)]:a.plot([x,x],[y0,y0+n],lw=6,color=pal[j],solid_capstyle='butt')
        right[j]+=n
        l+=n
    l+=12
save('flow')
a=page(1,'营销响应的方向与不确定性','点为当期估计，横线为 95% 区间。跨零表示方向不确定，观察关联无法证明因果。','15 组估计',(.13,.16,.77,.57))
z=read('causal').query("test=='current'")
for j,c in enumerate(C):
    t=z[z.category==c].set_index('input').loc[X]
    a.errorbar(t.estimate,np.arange(5)+(j-1)*.21,xerr=[t.estimate-t.lo,t.hi-t.estimate],fmt='o',capsize=4,lw=2.4,color=pal[j],label=names[j])
a.axvline(0,ls='--',color=ink)
a.set(yticks=range(5),yticklabels=labels,xlabel='响应系数')
a.legend(ncol=3,loc='lower right',frameon=False)
save('forest')
a=page(2,'误差集中在哪些预测窗口？','横轴为训练月数，纵轴为预测步长。高度为三个品类的平均 sMAPE，峰值对应异常目标月。',f'峰值  {err.max():.1f}%',(.05,.1,.90,.68),True)
xx,yy=np.meshgrid(np.arange(60,111),np.arange(1,6))
a.plot_surface(xx,yy,err.T,cmap=ramp,edgecolor='white',linewidth=.45,rcount=5,ccount=51)
a.contourf(xx,yy,err.T,offset=-23,cmap=ramp,levels=12,alpha=.85)
a.set(zlim=(-23,err.max()+3),zticks=[0,20,40,60,80],xlabel='训练月数',ylabel='步长',zlabel='sMAPE (%)',yticks=range(1,6))
save('terrain')
a=page(2,'同一组预测起点，哪种模型更稳定？','圆点为各起点五步、三品类的平均误差。上方半密度展示分布，白点为中位数，粗线为四分位区间。','51 个起点',(.15,.17,.78,.57))
for i,k in enumerate(['V7','lgb','xgb','hierarchy','staff','media']):
    v=series[k].mean(1)
    x=np.linspace(v.min(),v.max(),200)
    f=gaussian_kde(v)(x)
    col=[mint,blue,violet,red,gold,'#1495c7'][i]
    a.fill_between(x,i,i+.52*f/f.max(),color=col,alpha=.7)
    a.scatter(v,i-rng.uniform(.08,.32,len(v)),s=16,color=col)
    a.plot(np.quantile(v,[.25,.75]),[i,i],color=ink,lw=4)
    a.scatter(np.median(v),i,c='white',edgecolor=ink,zorder=5)
a.set(yticks=range(6),yticklabels=['V7','LightGBM','XGBoost','层级模型','staff','media'],xlabel='平均 sMAPE (%)')
save('rain')
a=page(2,'哪些特征推动了树模型的预测？','LightGBM 基学习器的 TreeSHAP，解释对数残差。颜色由蓝至红表示特征值从低到高，零贡献不代表因果无效。','765 条分解',(.19,.17,.73,.56))
features=['男装','女装','珠宝','步长','季节 sin','季节 cos','当前残差','上期残差','去年同期残差','平均残差']+[s+'同比（对数）' for s in labels]
order=np.argsort(abs(sh[:,:15]).mean(0))[-9:]
for i,j in enumerate(order):
    val=sh[:,j]
    bins=np.histogram_bin_edges(val,45)
    offsets=np.zeros(len(val))
    for k in range(1,47):
        ix=np.flatnonzero(np.digitize(val,bins)==k)
        rng.shuffle(ix)
        offsets[ix]=np.arange(len(ix))-(len(ix)-1)/2
    a.scatter(val,i+.39*offsets/max(1,abs(offsets).max()),c=sh[:,16+j],cmap='coolwarm',alpha=.65,s=10,lw=0)
a.axvline(0,color=ink,lw=.8)
a.set(yticks=range(9),yticklabels=np.array(features)[order],xlabel='SHAP 贡献值')
save('shap')
a=page(2,'9 月的异常并非每年发生','每格按目标月汇总可用步长与品类，单位为 %。灰色留白为无回测值，边缘月份的可用步长较少。','1994 — 1998')
grid=oof.groupby('t').sMAPE.mean().reindex(range(60,120)).values.reshape(5,12)
a.imshow(grid,cmap=ramp,aspect='auto',norm=mpl.colors.PowerNorm(.55,vmin=0))
for (i,j),v in np.ndenumerate(grid):
    if np.isfinite(v):a.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>13 else ink)
a.grid(False)
a.set(xticks=range(12),xticklabels=[str(i)+' 月' for i in range(1,13)],yticks=range(5),yticklabels=range(1994,1999))
save('calendar')
a=page(3,'年末销售预测的上下界有多宽？','由浅至深为附件 6 的 95%、80% 单项区间，实线为附件 5 点预测。各品类独立刻度，单位为万。','1998 年 8 — 12 月')
a.remove()
bands=pd.read_csv(next(src.glob('附件6*')))
for j,k in enumerate(C):
    ax=fig.add_axes([.08+j*.307,.19,.25,.51],facecolor='none')
    t=np.arange(8,13)
    for q,alpha in [(95,.14),(80,.33)]:
        ax.fill_between(t,bands[f'{k}_lo{q}']/1e4,bands[f'{k}_hi{q}']/1e4,color=pal[j],alpha=alpha)
    ax.plot(t,p[-1,:,j]/1e4,'o-',lw=3,color=pal[j])
    ax.set_title(names[j],color=pal[j],weight='bold')
    ax.set_xticks(t)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.2)
save('fan')
a=page(3,'联合命中与区间宽度需要一起看','每列为一个起点。蓝色命中，红色漏出。右侧为命中次数和平均相对宽度。投影带经过历史筛选，压力情景不作统计保证。','95% 档',(.16,.18,.75,.52))
cov=read('coverage').query('q==.95')
proj=read('calibration_search').query("q==.95 and transform=='asymmetric' and order==2")
for j,z in enumerate([cov[cov.method=='bootstrap'],cov[cov.method=='joint'],proj,cov[cov.method=='stress']]):
    a.scatter(z.n,[j]*28,c=np.where(z.joint,blue,red),s=128,marker='s')
    a.text(112,j,f'{z.joint.sum()}/28     {z.relative_width.mean():.1%}',va='center',weight='bold')
a.set(xlim=(82,119),ylim=(-.6,3.6),yticks=range(4),yticklabels=['重抽样','联合统计带','路径投影','压力情景'],xlabel='训练月数')
save('coverage')
rect=(.05,.105,.9,.68)
a=page(4,'收益、尾部表现与调整幅度','紫点为候选集内非支配解。前两项越大越好，调整幅度为 25 个资源月相对参考值的平均绝对变化，越小越好。',f'{front.sum()} / {len(pool)}',rect,True)
for mask,col,s,alpha in [(~front,blue,10,.18),(front,violet,29,.87)]:
    a.scatter(*scores[mask].T,color=col,s=s,alpha=alpha)
for j,v in enumerate(metrics):
    a.scatter(*v,color=[blue,mint,gold,red][j],s=90,edgecolors='white',label=titles[j])
a.legend(loc='upper left',bbox_to_anchor=(-.45,.92),frameon=False)
a.set(xlabel='平均增量',ylabel='尾部增量',zlabel='调整幅度 (%)')
save('frontier')
a=page(4,'邮寄与印刷如何共同影响销售估计？','1998 年 8 月当期响应模型。其余三项固定参考配置，网格仅用于敏感性分析，未施加五个月的累计预算。','8 月情景',rect,True)
mx,my=np.meshgrid(np.linspace(.85,1.15,31),np.linspace(.85,1.15,31))
mz=((mx[:,:,None]**beta[0,0]+my[:,:,None]**beta[0,3]-2)@base[0])
a.plot_surface((mx-1)*100,(my-1)*100,mz,cmap=ramp,edgecolor='white',linewidth=.25)
a.set(xlabel='邮寄变化 (%)',ylabel='印刷变化 (%)',zlabel='销售增量')
save('response')
a=page(4,'同一预算下的资源取舍','每轴按图中四套方案的最小值至最大值归一化。前五轴为各月相对参考值的平均绝对变化（%），尾部取最差 5% 情景的平均销售增量。','四套方案')
arr=np.c_[100*abs(plans/ref-1).mean(1),metrics[:,:2]]
norm=(arr-arr.min(0))/np.maximum(np.ptp(arr,axis=0),1e-9)
for i in [0,2,3,1]:
    a.plot(range(7),norm[i],marker=['s','o','^','D'][i],lw=4 if i==1 else 2,ls='-' if i==1 else '--',label=titles[i],color=pal[i])
for j in range(7):
    a.axvline(j,alpha=.16,color=ink)
    for y0,fun in [(-.09,min),(1.1,max)]:
        a.text(j,y0,f'{fun(arr[:,j]):,.1f}',ha='center',size=11)
a.set(xticks=range(7),xticklabels=labels+['平均增量','尾部增量'],ylim=(-.15,1.2),yticks=[])
a.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
save('parallel')
z=read('monthly').query("plan=='balanced'")
delta=z[['gain_'+k for k in X]].sum().values
np.testing.assert_allclose(delta.sum(),metrics[1,0])
a=page(4,'平衡方案的增量来自哪里？','五个月合计，绿色为增加，红色为减少。分解遵循 V7 加性响应假设，数值为模拟销售增量，未扣除成本。',f'合计  +{delta.sum():,.0f}')
start=0
for i,v in enumerate([*delta,delta.sum()]):
    if i==5:start=0
    a.bar(i,v,bottom=start,width=.65,color=blue if i==5 else mint if v>=0 else red)
    a.text(i,max(start,start+v)+350,f'{v:+,.0f}',ha='center',weight='bold')
    start+=v
    if i<5:a.plot([i+.325,i+.675],[start]*2,color=ink,ls=':')
a.set(xticks=range(6),xticklabels=labels+['净增量'],ylim=(min(0,np.cumsum(delta).min())-800,np.cumsum(delta).max()*1.15))
a.axhline(0,color=ink,lw=1)
save('waterfall')
pdf.close()
from plotly.offline import get_plotlyjs
bundle=dict(series=series,metrics=metrics,scores=scores,front=front,pool=pool,plans=plans,ref=ref,base=base,beta=beta,paths=paths,limits=limits,cap=cap,lo=hist.min(0),hi=hist.max(0),surface=mz,pages=pages)
def encode(x):return x.tolist()
(here/'index.html').write_text((here/'template.html').read_text().replace('LIBRARY_JS',get_plotlyjs()).replace('ATLAS_JSON',json.dumps(bundle,default=encode,allow_nan=False,ensure_ascii=False)))
