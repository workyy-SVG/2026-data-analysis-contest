"""V10 standalone visual supplement. Reads frozen outputs only."""
import sys
sys.dont_write_bytecode=True
import sys,json,hashlib,itertools,warnings
warnings.filterwarnings("ignore",message="X does not have valid feature names")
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
code=Path(__file__).resolve().parent
dest=Path(sys.argv[1]).resolve()
here=dest/'atlas'
here.mkdir(exist_ok=True)
root=code.parent/'engine'/'V7'
src=dest/'baseline'
def read(k):
    path=dest/(k+'.csv')
    if not path.exists(): path=src/(k+'.csv')
    if not path.exists(): path=src/'V7'/(k+'.csv')
    return pd.read_csv(path)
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
plans=np.array([read(k)[X].values for k in ['guard','balanced','expected','附件7_配置方案']])
titles=['高保护','平衡','限档期望','正式方案']
limits=hist.max(0)*5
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
pool=np.array([np.array(z).T for z in itertools.product(*options)])
assert (pool.sum(1)<=limits+1e-6).all()
scores=np.array([evaluate(z) for z in pool])
metrics=np.array([evaluate(z) for z in plans])
np.testing.assert_allclose(metrics[:,:2],read('tradeoff').set_index('plan').loc[['guard','balanced','expected','official'],['mean','tail']])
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
series['V10']=err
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
ink,blue,mint,violet,red,gold='#0b1a3c','#1646fa','#00b598','#8535ff','#ff405d','#F99D25'
pal=[blue,mint,violet,red]
ramp=LinearSegmentedColormap.from_list('marine',['#dcf6fd','#21c9bf','#2863ed','#733cd7','#ff5670'])
mpl.rcParams.update({'font.family':('Microsoft YaHei' if sys.platform=='win32' else 'Noto Sans CJK JP'),'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelpad':10,'pdf.fonttype':3,'svg.fonttype':'path'})
pdf=PdfPages(here/'V10-Atlas.pdf')
pages=[]
night='#081734'
ice='#55F8DE'
spectral=LinearSegmentedColormap.from_list('electric',['#2455ff','#16c9ff','#50ffce','#f2fb62','#ff9a34','#ff407b'])
def page(q,title,note,stat,rect=(.105,.16,.82,.57),three=False):
    global fig
    k=len(pages)+1
    bg=night if three else '#FFFFFF'
    fg='#ffffff' if three else ink
    accent=ice if three else [blue,'#6738dd',blue,'#007769'][q-1]
    fig=plt.figure(figsize=(16,9),facecolor=bg)
    def block(x,y,w,h,color):
        fig.add_artist(mpl.patches.Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,ec='none'))
    block(.047,.918,.035,.048,accent)
    fig.text(.064,.942,f'{k:02}',ha='center',va='center',color=bg,size=15,fontfamily='DejaVu Sans',weight='bold')
    fig.text(.094,.93,'问题 '+str(q)+'    /    '+['多源证据','销售结构与响应','多期预测与区间','资源配置'][q-1],size=14,weight='bold',color=accent)
    fig.text(.95,.93,'RETAIL     /     1998      +      V10',ha='right',size=12,weight='bold',fontfamily='DejaVu Sans',color=accent)
    fig.text(.045,.811,title,size=30,weight='bold',color=fg)
    block(.047,.094,.906,.0015,'#365379' if three else '#cbdaea')
    fig.text(.048,.042,note,color='#C1D8FB' if three else '#455a78',size=12)
    pages.append(title)
    if not three:
        fig.text(.95,.815,stat,ha='right',size=25,color=accent,weight='bold')
        ax=fig.add_axes(rect,facecolor='white')
        ax.tick_params(length=0,pad=8)
        ax.grid(axis='y',color='#dbe6f4')
        ax.set_axisbelow(True)
        return ax
    ax=fig.add_axes((.31,.123,.665,.665),projection='3d',facecolor=night)
    ax.set_box_aspect((2.15,1.08,.94),zoom=1.29)
    ax.view_init(27,-63)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.label.set_color('#e1f2ff')
        axis.set_pane_color((.06,.15,.31,1))
        axis._axinfo['grid'].update(color='#294974',linewidth=.74)
        axis.line.set_color('#5081bb')
        axis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.tick_params(colors='#c9e7ff',labelsize=10)
    ax.zaxis.labelpad=13
    return ax
def focus(value,label,rows,colors):
    fig.text(.048,.685,label,color='#bed4fa',size=15)
    fig.text(.044,.554,value,color=ice,size=49,weight='bold',fontfamily='DejaVu Sans')
    m=fig.add_axes([.05,.17,.233,.31],facecolor=night)
    m.axis('off')
    top=max(abs(y) for x,y,t in rows)
    for i,((name,v,txt),col) in enumerate(zip(rows,colors)):
        h=1-(i+.25)/len(rows)
        m.text(0,h,name,color='#cedfff',va='center',size=13)
        m.text(1,h,txt,ha='right',color='white',weight='bold',va='center',size=13)
        m.barh(h-.10,1,height=.034,color='#1d365a')
        m.barh(h-.10,abs(v)/top,height=.034,color=col)
    m.set(xlim=(0,1),ylim=(0,1.04))
def save(key):
    pdf.savefig(fig)
    for ext in ['svg','png']:fig.savefig(here/(key+'.'+ext),dpi=240)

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
        a.add_patch(PathPatch(MPath([(0,l),(.46,l),(.54,r),(1,r),(1,r+n),(.54,r+n),(.46,l+n),(0,l+n),(0,l)],[1,4,4,4,2,4,4,4,79]),fc=pal[j],alpha=.75,ec='white',lw=.6))
        for x,y0 in [(0,l),(1,r)]:a.plot([x,x],[y0,y0+n],lw=6,color=pal[j],solid_capstyle='butt')
        right[j]+=n
        l+=n
    l+=12
save('flow')
a=page(2,'营销弹性随响应时间改变','实心为当期，空心为滞后一期。线段为 95% HAC 区间。方向翻转提示估计对时点敏感，不能据此确认因果。','15 组对照')
a.remove()
for j,c in enumerate(C):
 a=fig.add_axes([.098+j*.303,.205,.235,.49])
 for k,spec in enumerate(['current','lag1']):
    t=resp[(resp.category==c)&(resp.spec==spec)].set_index('input').loc[X]
    a.errorbar(t.estimate,np.arange(5)+(.12 if k==0 else -.12),xerr=[t.estimate-t.lo95,t.hi95-t.estimate],fmt='o',capsize=3,lw=2,color=pal[j],mfc='white' if k else pal[j])
 a.axvline(0,ls=':',color=ink)
 a.set(yticks=range(5),yticklabels=labels,xlim=(-.9,1.4),ylim=(-.5,4.5))
 a.set_title(names[j],color=pal[j],weight='bold')
 a.grid(axis='y',alpha=.2)







save('forest')
sep=oof[oof.t%12==8].groupby('t').sMAPE.mean()
a=page(3,'四个 9 月，误差集中在两个年份','同一个目标月的预测按步长和品类平均。虚线为所有滚动预测的平均 sMAPE。每年只有一次实际 9 月。',f'9 月均值  {sep.mean():.2f}%')
a.grid(False)
a.barh(range(4),sep,color=['#be5333',blue,blue,'#be5333'],height=.54)
a.axvline(oof.sMAPE.mean(),ls='--',color=ink)
for i,v in enumerate(sep):a.text(v+1,i,f'{v:.2f}%',va='center',weight='bold')
a.set(yticks=range(4),yticklabels=[f'{j} 年' for j in range(1994,1998)],xlim=(0,97),xlabel='sMAPE (%)')
a.invert_yaxis()












save('terrain')
a=page(3,'六种模型的误差分布','圆点为各起点五步、三品类的平均误差。上方半密度展示分布，白点为中位数，粗线为四分位区间。','51 个起点',(.15,.17,.78,.57))
for i,k in enumerate(['V10','lgb','xgb','hierarchy','staff','media']):
    v=series[k].mean(1)
    x=np.linspace(v.min(),v.max(),200)
    f=gaussian_kde(v)(x)
    col=[mint,blue,violet,red,gold,'#1495c7'][i]
    a.fill_between(x,i,i+.52*f/f.max(),color=col,alpha=.7)
    a.scatter(v,i-rng.uniform(.08,.32,len(v)),s=16,color=col)
    a.plot(np.quantile(v,[.25,.75]),[i,i],color=ink,lw=4)
    a.scatter(np.median(v),i,c='white',edgecolor=ink,zorder=5)
a.set(yticks=range(6),yticklabels=['V10','LightGBM','XGBoost','层级模型','staff','media'],xlabel='平均 sMAPE (%)')
save('rain')
a=page(3,'哪些特征推动了树模型的预测？','LightGBM 基学习器的 TreeSHAP，解释对数残差。颜色由蓝至红表示特征值从低到高，零贡献不代表因果无效。','765 条分解',(.19,.17,.73,.56))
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
a=page(3,'1997 年 9 月的误差最突出','每格按目标月汇总可用步长与品类，单位为 %。灰色留白为无回测值，边缘月份的可用步长较少。','1994 — 1998')
grid=oof.groupby('t').sMAPE.mean().reindex(range(60,120)).values.reshape(5,12)
a.imshow(grid,cmap=LinearSegmentedColormap.from_list('seasons',['#edf7ff','#92c5ee','#2369b6','#133766','#071833']),aspect='auto',norm=mpl.colors.PowerNorm(.42,vmin=0))
for i in range(11):a.axvline(i+.5,color='white',lw=3)
for i in range(4):a.axhline(i+.5,color='white',lw=3)
for i in [0,3]:a.add_patch(mpl.patches.Rectangle((7.52,i-.48),.96,.96,fill=False,lw=3,ec='#ffad16'))
for (i,j),v in np.ndenumerate(grid):
    if np.isfinite(v):a.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>11 else ink,weight='bold')
a.grid(False)
a.set(xticks=range(12),xticklabels=[str(i)+' 月' for i in range(1,13)],yticks=range(5),yticklabels=range(1994,1999))
save('calendar')
a=page(3,'年末销售预测的上下界有多宽？','灰线为过去 12 月，浅深依次为 95%、80% 单项区间，实线为附件 5 点预测。各品类独立刻度，单位为万。','1998 年 8 — 12 月')
a.remove()
bands=pd.read_csv(next(src.glob('附件6*')))
for j,k in enumerate(C):
    ax=fig.add_axes([.072+j*.31,.19,.254,.51],facecolor="none")
    ax.plot(np.arange(-4,8),y[-12:,j]/1e4,lw=2,color='#60728c')
    ax.axvline(7.5,color=ink,ls=':',lw=1)
    ax.plot([7,8],[y[-1,j]/1e4,p[-1,0,j]/1e4],ls='--',color=pal[j])
    t=np.arange(8,13)
    for q,alpha in [(95,.18),(80,.51)]:
        ax.fill_between(t,bands[f'{k}_lo{q}']/1e4,bands[f'{k}_hi{q}']/1e4,color=pal[j],alpha=alpha)
    ax.plot(t,p[-1,:,j]/1e4,'o-',lw=3,color=pal[j])
    ax.set_title(names[j],color=pal[j],weight='bold')
    ax.set_xticks([-4,0,4,7,9,12],['97.8','12','98.4','7','9','12'])
    ax.tick_params(labelsize=10)
    ax.annotate(f'{p[-1,-1,j]/1e4:.2f}',(12,p[-1,-1,j]/1e4),xytext=(2,7),textcoords='offset points',color=pal[j],weight='bold')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y',alpha=.2)
save('fan')
a=page(3,'联合命中与区间宽度需要一起看','每列为一个起点。蓝色命中，红色漏出。右侧为命中次数和平均相对宽度。投影带经过历史筛选，压力情景不作统计保证。','95% 档',(.16,.18,.75,.52))
cov=read('coverage').query('q==.95')
proj=read('calibration_search').query("q==.95 and transform=='asymmetric' and order==2")
for j,z in enumerate([cov[cov.method=='bootstrap'],cov[cov.method=='joint'],proj,cov[cov.method=='stress']]):
    a.scatter(z.n,[j]*28,c=np.where(z.joint,blue,red),s=205,marker='s')
    a.text(112,j,f'{z.joint.sum()}/28     {z.relative_width.mean():.1%}',va='center',weight='bold')
a.set(xlim=(82,119),ylim=(-.6,3.6),yticks=range(4),yticklabels=['重抽样','联合统计带','路径投影','压力情景'],xlabel='训练月数')
save('coverage')
rect=(.05,.105,.9,.68)
a=page(4,'收益、尾部表现与调整幅度','青点为候选集内非支配解。前两项越大越好，调整幅度为 25 个资源月相对参考值的平均绝对变化，越小越好。',f'{front.sum()} / {len(pool)}',rect,True)
a.computed_zorder=False
for mask,col,s,alpha in [(~front,'#448dff',16,.7),(front,ice,31,.88)]:
    a.scatter(*scores[mask].T,color=col,s=s,alpha=alpha,depthshade=False)
for j,v in enumerate(metrics):
    a.scatter(*v,color=['#73a6ff',ice,gold,'#ff4888'][j],s=180,zorder=12,edgecolors='white',label=titles[j])
focus(f'{metrics[3,0]:,.0f}','正式方案  /  模拟平均销售增量',[(titles[j],v[0],f'{v[0]:,.0f}') for j,v in enumerate(metrics)],['#73a6ff',ice,gold,'#ff4888'])
a.view_init(24,-54)
fig.text(.95,.818,f'{front.sum()} / {len(pool)}   非支配解',color=ice,size=17,ha='right')
a.set(xlabel='平均增量',ylabel='尾部增量',zlabel='调整幅度 (%)')
save('frontier')
a=page(4,'邮寄与印刷如何共同影响销售估计？','1998 年 8 月当期响应模型。其余三项固定参考配置，网格仅用于敏感性分析，未施加五个月的累计预算。','8 月情景',rect,True)
mx,my=np.meshgrid(np.linspace(.85,1.15,31),np.linspace(.85,1.15,31))
mz=((mx[:,:,None]**beta[0,0]+my[:,:,None]**beta[0,3]-2)@base[0])
a.plot_surface((mx-1)*100,(my-1)*100,mz,cmap=spectral,edgecolor='#0d225a',linewidth=.43)
focus(f'{mz[-1,-1]:+,.0f}','两项均增加 15%  /  销售增量',[(f'两项均 {i:+d}%',mz[15+i,15+i],f'{mz[15+i,15+i]:+,.0f}') for i in [-15,-5,5,15]],['#ff6083','#ffaf56',ice,ice])
a.view_init(23,-69)
a.set(xlabel='邮寄变化 (%)',ylabel='印刷变化 (%)',zlabel='销售增量')
save('response')
z=read('monthly').query("plan=='official'")
a=page(4,'8 月回落，年末增长由页数与印刷支撑','按销售发生月列示，含上期投入影响。青色为正贡献，橙色为负贡献，深色列为合计。各格独立取整。','正式方案')
a.grid(False)
v=z[['gain_'+c for c in X]+['gain']].values
for (i,j),n in np.ndenumerate(v):
 alpha=1 if j==5 else .09+.86*abs(n)/abs(v[:,:5]).max()
 a.add_patch(mpl.patches.Rectangle((j-.48,i-.47),.96,.94,fc=ink if j==5 else ('#007268' if n>=0 else '#b84b26'),alpha=alpha))
 a.text(j,i,f'{n:+,.0f}',ha='center',va='center',weight='bold',size=15,color='white' if alpha>.62 else ink)
a.set(xticks=range(6),xticklabels=labels+['净变化'],yticks=range(5),yticklabels=[f'{k} 月' for k in range(8,13)],ylim=(4.5,-.5),xlim=(-.5,5.5))
a.xaxis.tick_top()










save('parallel')
z=read('monthly').query("plan=='official'")
delta=z[['gain_'+k for k in X]].sum().values
np.testing.assert_allclose(delta.sum(),metrics[3,0])
a=page(4,'电话线路贡献了最大销售增量','五个月合计，绿色为增加，红色为减少。分解遵循 V10 加性响应假设，数值为模拟销售增量，未扣除成本。',f'合计  +{delta.sum():,.0f}')
start=0
for i,v in enumerate([*delta,delta.sum()]):
    if i==5:start=0
    a.bar(i,v,bottom=start,width=.74,color=blue if i==5 else mint if v>=0 else red)
    a.text(i,max(start,start+v)+350,f'{v:+,.0f}',ha='center',weight='bold')
    start+=v
    if i<5:a.plot([i+.325,i+.675],[start]*2,color=ink,ls=':')
a.set(xticks=range(6),xticklabels=labels+['总增量'],ylim=(min(0,np.cumsum(delta).min())-800,np.cumsum(delta).max()*1.15))
a.axhline(0,color=ink,lw=1)
save('waterfall')
# Additional question-specific figures
audit=json.loads((src/'V7/audit/audit.json').read_text())
steps=audit['sequential']
a=page(1,'1,040 条反馈中，404 条进入分析','按顺序记录每一步剩余数量。重复剔除按原记录计，范围与字段定义见审计表。','客户反馈')
v=[audit['raw']]+[r['retained'] for r in steps]
bars=a.bar(range(len(v)),v,color=[blue]+[mint]*(len(v)-1))
a.bar_label(bars,padding=5)
a.set(xticks=range(len(v)),xticklabels=['原始']+[r['rule'] for r in steps],ylim=(0,max(v)*1.15),ylabel='保留记录数')
a.tick_params(axis='x',labelsize=10)
save('audit')
a=page(1,'加入外部信息后，平均误差均上升','相对固定预测的 sMAPE 差值，正值表示退步。误差线为长度 5 的配对循环分块重抽样区间，未作多重比较校正。','5,000 次重抽样')
v=read('final_ablation').iloc[1:8]
for j,r in enumerate(v.itertuples()):
    a.plot([r.lo,r.hi],[j,j],color=blue,lw=3)
    a.scatter(r.delta,j,color=red,s=70,zorder=3)
a.axvline(0,color=ink,ls=':')
a.set(yticks=range(7),yticklabels=['反馈','活动','市场','全部','反馈与活动','反馈与市场','活动与市场'],xlabel='误差变化（百分点）')
save('sources')
a=page(2,'趋势、季节与异常如何分离？','对数销售额采用 12 月周期的稳健 STL。各分量移除自身均值，仅供历史描述，不输入滚动预测。','115 个月')
from statsmodels.tsa.seasonal import STL
a.remove()
panels=[fig.add_axes([.105,.565-h*.205,.81,.152],facecolor='none') for h in range(3)]
for j in range(3):
    fit=STL(np.log(y[:,j]),period=12,robust=True).fit()
    for h,v in enumerate([fit.trend,fit.seasonal,fit.resid]):
        ax=panels[h]
        ax.plot(np.arange(115)/12+1989,v-v.mean(),color=pal[j],label=names[j],lw=1.4)
        ax.set_ylabel(['趋势','季节','残差'][h])
        if h!=2:ax.set_xticks([])
        if h==0 and j==2:
            handles=[mpl.lines.Line2D([],[],color=pal[k],label=names[k]) for k in range(3)]
            ax.legend(handles=handles,ncol=3,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
save('decomposition')
a=page(2,'共同波动在时间上稳定吗？','每期以前缀回归去除月份、趋势和五项资源，再取最近 36 期残差偏相关。价格缺失，无法据此识别互补或替代。','36 个月窗口')
v=read('rolling')
for j,key in enumerate(['MW','MJ','WJ']):
    a.plot(1989+(v.n-1)/12,v[key],color=pal[j],lw=2,label=['男装与女装','男装与珠宝','女装与珠宝'][j])
a.axhline(0,color=ink,lw=.8)
a.legend(ncol=3,frameon=False)
a.set_ylim(-1,1)
save('relations')
a=page(3,'更换模型能否稳定改善预测？','差值为前者减后者，圆点为历史均值，横线为配对分块 95% 区间。模型设计使用过历史数据，结果仍需未来检验。','51 个起点',(.2,.18,.71,.52))
for j,r in enumerate(read('paired').itertuples()):
    a.plot([r.lo,r.hi],[j,j],lw=5,color=pal[j])
    a.scatter(r.delta,j,color=ink,s=80,zorder=4)
    a.text(r.delta,j+.13,f'{r.delta:+.3f}',ha='center')
a.axvline(0,ls=':',color=ink)
a.set(yticks=range(4),yticklabels=['V4 - 正式','V7 - 正式','嵌套 - 正式','联合 - 独立'],ylim=(-.45,3.5),xlabel='sMAPE 差值（百分点）')
save('paired')
a=page(3,'区间缩窄后覆盖率如何变化？','每档 28 个滚动起点共 420 个单项结果，重叠窗口不独立。标签为平均相对宽度，虚线为理想覆盖线。','单项校准')
a.plot([76,102],[76,102],ls='--',color=ink)
for j,v in enumerate([read('coverage').query("method=='marginal'"),read('adaptive')]):
    z=v.groupby('q').mean(numeric_only=True)
    a.plot(z.index*100,z.marginal*100,'o-',lw=3,color=pal[j],label=['正式','动态试验'][j])
    for q,r in z.iterrows():a.annotate(f'{r.relative_width:.1%}',(q*100,r.marginal*100),xytext=(10,6-20*j),textcoords='offset points')
a.legend(frameon=False)
a.set(xlabel='名义覆盖率 (%)',ylabel='实际覆盖率 (%)',ylim=(74,104),xlim=(76,103))
save('calibration')
a=page(4,'邮寄和印刷成本可以同时上涨多少？','蓝色区域为正式配置维持最优的成本组合。单位为销售额等价成本，其他资源单价须同时位于各自临界值内。','成本边界')
v=read('costs').set_index('resource').upper
a.fill_between([0,v.mail],0,v['print'],color=blue,alpha=.24)
a.plot([0,v.mail,v.mail],[v['print'],v['print'],0],lw=3,color=blue)
a.scatter(v.mail,v['print'],s=120,color=red)
a.text(v.mail,v['print']+.05,f"({v.mail:.4f}, {v['print']:.4f})",ha='center')
a.set(xlim=(0,1.35*v.mail),ylim=(0,1.35*v['print']),xlabel='邮寄单价',ylabel='印刷单价')
save('cost')
a=page(4,'增量最高的方案，月度保护最弱','横轴为 624 个情景的平均销售增量。纵轴为基准销量下渠道失效与滞后组合的最低月比，未覆盖全部反转情景。','四种配置')
a.axhspan(95,101,color=mint,alpha=.13)
a.axhline(95,color=ink,lw=1,ls='--')
a.text(62000,96,'示例门槛 95%',ha='right')
for i,r in enumerate(read('tradeoff').itertuples()):
    a.scatter(r.mean,100*r.floor,s=210,color=[red,blue,mint,violet][i])
    a.annotate(['正式','限档','平衡','高保护'][i]+f'  {r.mean:,.0f}  /  {r.floor:.2%}',(r.mean,100*r.floor),xytext=(-13 if not i else 13,[-2,0,-7,5][i]),ha='right' if not i else 'left',textcoords='offset points')
a.set(xlim=(0,65000),ylim=(77,101),xlabel='模拟平均销售增量',ylabel='最低月比 (%)')





save('constraints')

pdf.close()
from plotly.offline import get_plotlyjs
bundle=dict(forecast=p[-1],bands=bands.to_dict("records"),history=y[-12:],series=series,metrics=metrics,scores=scores,front=front,pool=pool,plans=plans,ref=ref,base=base,beta=beta,paths=paths,limits=limits,cap=cap,lo=hist.min(0),hi=hist.max(0),surface=mz,pages=pages)
def encode(x):return x.tolist()
(here/'index.html').write_text((code/'template.html').read_text().replace('LIBRARY_JS',get_plotlyjs()).replace('ATLAS_JSON',json.dumps(bundle,default=encode,allow_nan=False,ensure_ascii=False)))