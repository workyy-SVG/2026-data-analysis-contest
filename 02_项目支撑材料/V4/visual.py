"""30 幅中文图与离线浏览器。"""
import json,base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties,findfont

font=FontProperties(fname=findfont(FontProperties(family=['Noto Sans CJK JP','Microsoft YaHei','PingFang SC','SimHei']),fallback_to_default=False))
navy,teal,orange,red='#3072F5','#00AB90','#FF992F','#F34F72'
blue,navy=navy,"#142F57"
colors=[blue,teal,orange,red]
mpl.rcParams.update({'font.family':font.get_name(),'font.size':10,'text.color':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b9cbd4',
    'axes.prop_cycle':mpl.cycler(color=colors),'axes.unicode_minus':False,'pdf.fonttype':42,
    'ytick.color':navy,'xtick.color':navy,'lines.linewidth':1.9,'svg.hashsalt':'contest'})
out=Path('charts')
out.mkdir()
index=[]
def read(n):
    return pd.read_csv(n+'.csv')
def start(n=1):
    global fig
    fig,ax=plt.subplots(1,n,figsize=(9.6,5.4),squeeze=False)
    fig.subplots_adjust(left=.16,right=.96,top=.715,bottom=.165,wspace=.39)
    for a in ax[0]:
        a.set_axisbelow(True)
        a.grid(axis='y',color='#e2ebf0',lw=.65)
    return ax[0][0] if n==1 else ax[0]
def save(code,title,note):
    sections={'A':('数据审计',teal),'B':('销售结构',blue),'C':('预测检验','#8656EC'),'D':('经营决策','#F68626'),'E':('专题研究','#F34F72')}
    section,color=sections.get(code[0],("模型评估",blue))
    fig.set_facecolor('#F4F8FF')
    from matplotlib.patches import FancyBboxPatch
    fig.add_artist(FancyBboxPatch((.03,.112),.94,.655,boxstyle='round,pad=.012,rounding_size=.024',
                                  facecolor='white',edgecolor='none',transform=fig.transFigure,zorder=-1))
    fig.text(.049,.885,code,color='white',size=12,weight='bold',
             bbox=dict(boxstyle='round,pad=.42',facecolor=color,edgecolor='none'))
    fig.text(.14,.88,title,size=17,weight='bold')
    fig.text(.95,.89,section,color=navy,ha='right',size=10)
    fig.text(.045,.811,note,size=9.6,color='#40577E')
    fig.text(.045,.042,'邮购零售    /    A 题研究     •     V4.0.0',color='#465F86',size=9)
    fig.text(.95,.042,f'{len(index)+1:02d}    /    30',ha='right',color=navy,size=9)
    for a in fig.axes:
        a.tick_params(labelsize=9)
        a.title.set_fontsize(10)
        if a.get_legend(): a.get_legend().get_frame().set_linewidth(0)
    formats=[('png',400),('svg',100),('pdf',100),('600.png',600),('jpg',150)]
    if code in ['B04','C03','C06','D02','D04','E04','F01']: formats.append(('8K.png',800))
    for ext,dpi in formats:
        fig.savefig(out/(code+'.'+ext),dpi=dpi,**({'pil_kwargs':{'compress_level':2}} if ext.endswith('png') else {}))
    plt.close(fig)
    index.append([code,title,note])
def bars(a,labels,values):
    a.barh(labels,values,color=[teal if v>=0 else red for v in values],height=.62)
    a.axvline(0,color=navy,lw=.7)
def heat(a,t,fmt='.0f',div=False):
    a.grid(False)
    im=a.imshow(t,aspect='auto',cmap=LinearSegmentedColormap.from_list('retail',['#2672EE','#F4F9FF','#F44262'] if div else ['#E6FCFA','#48D6BB','#347AF7','#5428B6']),**({'vmin':-1,'vmax':1} if div else {}))
    a.set_xticks(range(len(t.columns)),t.columns)
    a.set_yticks(range(len(t)),t.index)
    for (i,j),v in np.ndenumerate(t.values):
        if np.isfinite(v):
            a.text(j,i,format(v,fmt),ha='center',va='center',fontsize=9,
                color='white' if im.norm(v)>.77 or (div and v<-.5) else navy)
    fig.colorbar(im,ax=a,pad=.02)
names=['男装','女装','珠宝']
cats=['men','women','jewel']
X=['mail','page','phone','print','service']
labels=['邮寄量','页数','线路','广告','客服']
e=read('events')
m=e[e.category=='men']
f=read('forecast/selected_oof')
p=read('policies').set_index('policy')
plans=read('plans')
a=start()
bars(a,labels+names,[sum((read('quality').field==k)&(read('quality').grade=='C')) for k in X+cats])
save('A01','历史数据中的异常信号','115 个月  /  横轴为触发四分位、局部偏差或同比倍数规则的月份数，全部保留')
d=json.loads(Path('audit/audit.json').read_text(encoding='utf8'))
a=start()
v=[d['raw']]+[i['retained'] for i in d['sequential']]
a.plot(v,'o-',color=teal)
a.set_xticks(range(len(v)),['原始']+[i['rule'][:7] for i in d['sequential']],rotation=12)
a.set_ylim(0,max(v)*1.15)
for i,j in enumerate(v): a.text(i,j+35,str(j),ha='center')
save('A02','客户反馈逐步筛选','各步处理后保留的记录数  /  严格邮购口径')
a=start()
for i,k in enumerate(['record_count','activity','market']):
    a.scatter(np.where(m[k].values>(-1 if i==2 else 0))[0],np.full(sum(m[k]>(-1 if i==2 else 0)),i),marker='|',s=230)
a.set_yticks([0,1,2],['反馈','营销活动','市场记录'])
a.set_ylim(-.6,2.6)
a.set_xticks(range(0,115,12),range(1989,1999))
save('A03','多源信息的月度覆盖','男装口径  /  每条短线代表当月有记录、活动覆盖或市场编码可用')
a=start()
t=read('audit/ablation').set_index('model').loc[['feedback','activity','market','feedback+activity','feedback+market','activity+market','feedback+activity+market']]
a.errorbar(t.deltaMASE,range(7),xerr=[t.deltaMASE-t.lower,t.upper-t.deltaMASE],fmt='o',capsize=4)
a.set_yticks(range(7),['反馈','活动','市场','反馈＋活动','反馈＋市场','活动＋市场','全部加入'])
a.axvline(0,color=red)
save('A04','附加信息能否降低误差？','相对基础模型的 MASE 变化及 95% 区块重采样区间  /  零线右侧表示误差增加')
a=start()
for k,n in zip(cats,names):
    a.plot(e[e.category==k].sales.values/1e4,label=n)
a.set_xticks(range(0,115,12),range(1989,1999))
a.legend(ncol=3)
save('B01','三个品类的月度销售轨迹','销售额按原始单位除以 10,000  /  1989 年 1 月至 1998 年 7 月')
axes=start(3)
for a,col,title in zip(axes,['trend','season_index','robust_z'],['趋势','季节指数','稳健残差']):
    for k in cats: a.plot(e[e.category==k][col].values,lw=1)
    a.set_title(title)
    a.set_xticks([0,60,108],['1989','1994','1998'])
save('B02','销售结构分解','蓝色为男装，绿色为女装，橙色为珠宝  /  趋势沿用原始销售单位')
def matrix(d):
    return d.to_frame('v').assign(year=d.index.str[:4],month=d.index.str[-2:]).pivot(index='year',columns='month',values='v')
a=start()
heat(a,matrix(e.groupby('origin').sales.sum()/1e4),'.1f')
save('B03','旺季在一年中的位置','三类销售合计除以 10,000  /  空白月份尚未观测')
axes=start(2)
for a,y in zip(axes,[1994,1997]):
    s=e[e.origin==str(y)+'-09'].set_index('category')
    bars(a,names+['邮寄量'],list(s.loc[cats].sales_yoy*100)+[s.mail_yoy.iloc[0]*100])
    a.set_xlim(-110,110)
    a.set_title(str(y)+' 年 9 月')
save('B04','同为九月，冲击方向相反','与上年同月相比的变化（%）  /  同期变化无法单独证明因果关系')
a=start()
x=read('pearson').iloc[:,1:]
x.columns=x.index=labels
heat(a,x,'.2f',True)
save('B05','经营变量之间的线性关联','Pearson 相关系数  /  原始水平可能包含共同趋势')
axes=start(3)
for a,k,n in zip(axes,cats,names):
    for i,s in enumerate(['current','lag1']):
        t=read('response/response').query('category==@k and spec==@s').set_index('input').loc[X]
        a.hlines(np.arange(5)+i*.18,t.lo95,t.hi95,color=colors[i])
        a.scatter(t.estimate,np.arange(5)+i*.18,color=colors[i],s=18)
    a.set_yticks(range(5),labels)
    a.axvline(0,ls=':',color='gray')
    a.set_title(n)
save('B06','营销弹性对响应时间的敏感性','蓝色为同期，绿色为滞后一期  /  线段为 95% 区间')
a=start()
for i,j in enumerate([12,22,32,42,50]):
    a.barh(i,[j-4],color=blue)
    a.barh(i,4,left=j-4,color='#cfdae4')
    a.barh(i,5,left=j,color=teal)
a.set_yticks(range(5),sorted(f.origin.unique())[12::10][:4]+[f.origin.max()])
save('C01','滚动验证如何隔离未来信息','横轴为月序  /  深蓝为已结算起点，灰色为隔离期，绿色为五个月预测窗口')
a=start()
val=read('score4_all').assign(sample='all')
t=val[val['sample']=='all'].nsmallest(10,'MASE').iloc[::-1]
a.scatter(t.MASE,t.model,color=teal)
a.hlines(t.model,t.MASE.min()-.001,t.MASE,color=teal)
save('C02','历史回测表现靠前的十种方案','V4 对照组  /  横轴为平均 MASE，越小越好，微小差异不代表显著优势')
a=start()
heat(a,matrix(f.groupby('target').sMAPE.mean()))
save('C03','预测误差集中在哪些月份？','单元格为同一目标月跨起点及品类的平均 sMAPE（%）  /  留白为无回测')
a=start()
for k,n in zip(cats,names): a.plot(f[f.category==k].groupby('h').sMAPE.mean(),'o-',label=n)
a.set_xticks(range(1,6))
a.legend()
save('C04','预测步长与平均相对误差','横轴为向前预测的月数  /  纵轴为 sMAPE（%）')
a=start()
v=read('prefix4').query('60<=n<=110')
sel=['media','anchored','DMA','rolling','hybrid','specialist']
a.boxplot([v[v.model==k].groupby('origin').MASE.mean() for k in sel],tick_labels=sel,orientation='horizontal')
save('C05','模型在不同起点的误差分布','51 个起点的平均 MASE  /  箱体为中间 50%，圆圈为箱须以外的起点')
point=pd.read_csv(next(Path('submission').glob('附件5*')))
ci=pd.read_csv(next(Path('submission').glob('附件6*')))
axes=start(3)
for a,k,n in zip(axes,cats,names):
    y=e[e.category==k].sales.values[-19:]/1e4
    a.plot(range(-18,1),y,color=blue)
    for j,alpha in [(95,.13),(80,.32)]:
        a.fill_between(range(1,6),ci[f'{k}_lo{j}']/1e4,ci[f'{k}_hi{j}']/1e4,color=teal,alpha=alpha)
    a.plot(range(6),[y[-1]]+list(point[k]/1e4),'o-',ms=3,color=teal)
    a.axvline(.5,color=orange,ls=':')
    a.set_xticks([-18,-6,5],['97.01','98.01','98.12'])
    a.set_title(n)
save('C06','从历史销售到未来五个月','销售额除以 10,000  /  蓝线为历史，绿线为预测，深色带为 80%，浅色带为 95%')
a=start()
t=read('forecast/interval_oof').groupby('h')
for i,j in enumerate([80,95]):
    a.plot(t[f'coverage{j}'].mean()*100,'o-',label=str(j)+'%')
    a.axhline(j,ls=':',color=colors[i])
a.legend(ncol=2)
a.set_xticks(range(1,6))
save('C07','预测区间覆盖率随步长的变化','横轴为预测月数  /  纵轴为实际命中率（%），虚线为目标水平')
a=start()
t=read('spread').set_index('category').loc[cats]
for i,k in enumerate(['MAD_abs','mean_sd','sd_shift']):
    a.bar(np.arange(3)+i*.24,t[k],.23,label=['历史误差','模型分歧','经营假设'][i])
a.set_xticks(np.arange(3)+.24,names)
a.legend()
save('C08','不同来源的预测波动','对数尺度  /  三种离散程度的描述性比较，不能直接相加')
a=start()
def schedule(k):
    return plans[plans.policy==k][X].values
z=(schedule('F95')/schedule('base')-1)*100
heat(a,pd.DataFrame(z.T/100,index=labels,columns=range(8,13)),'.2f',True)
save('D01','推荐方案如何调拨资源？','横轴为月份，格内为相对 1997 年同期的变化比例  /  0.10 表示上调 10%')
months=np.arange(8,13)
a=start()
for i,(k,n) in enumerate(zip(['base','nominal','robust','F95'],['基准','名义','稳健对照','F95 推荐'])):
    a.bar(months+i*.2,[p.loc[k,f'm0_{m}']/1e4 for m in months],.19,label=n)
a.legend(ncol=2)
a.set_xticks(months+.3,months)
save('D02','四套配置的月度销售模拟','同期弹性假设  /  横轴为月份，销售额除以 10,000')
a=start()
b=np.array(json.loads(Path('allocation/summary.json').read_text(encoding='utf8'))['base_by_category'])
beta=read('response/response').query('spec=="current"').pivot(index='input',columns='category',values='estimate').loc[X,cats].values
gain=(b[:,None,:]*np.expm1(np.log(schedule('F95')/schedule('base'))[:,:,None]*beta)).sum((0,2))
np.testing.assert_allclose(gain.sum(),p.loc['F95','mean0'])
a.bar(labels,gain,bottom=np.cumsum(gain)-gain,color=teal)
a.bar(['合计'],gain.sum(),color=blue)
save('D03','推荐方案的销售增量来自哪里？','相对基准的同期增量，按资源逐项累计  /  原始销售单位')
a=start()
g=read('allocation/frontier')
a.hexbin(g.mean_now/1e4,g.floor/1e4,gridsize=38,mincnt=1,cmap='Blues',bins='log')
for i,k in enumerate(['nominal','robust','F95']):
    a.scatter(p.loc[k,'mean0']/1e4,p.loc[k,'worst']/1e4,label=k,color=colors[i+1],marker='D',s=38)
a.legend()
save('D04','平均增量与尾部风险','横轴为同期平均增量，纵轴为两种响应中较低的尾部均值  /  均除以 10,000，底图为原策略网格')
axes=start(2)
for a,k,title in zip(axes,['mean0','worst'],['同期平均增量','较低尾部增量']):
    a.plot(['90%','95%','98%','100%'],p.loc[['F90','F95','F98','F100'],k],'o-',color=teal)
    a.set_title(title)
save('D05','提高月度保底水平的代价','横轴为两种响应下月均销售相对基准的最低要求  /  纵轴为模拟增量')
a=start()
s=read('allocation/risk').pivot(index='policy',columns='spec',values='mean_lift').loc[X]
for i,k in enumerate(['current','lag1']):
    a.barh(np.arange(5)+.35*i,s[k],height=.33,label=['同期','滞后一期'][i])
a.set_yticks(np.arange(5)+.175,labels)
a.legend()
save('D06','只调整一项资源时的收益','原名义方案逐项实施  /  横轴为销售增量，负值表示低于基准')
a=start()
t=read('accuracy').query("period=='all'").sort_values('MASE',ascending=False)
for i,(_,row) in enumerate(t.iterrows()):
    a.plot([row.low,row.high],[i,i],color='#B8D2FD',lw=4)
    a.scatter(row.MASE-t.loc[t.model=="specialist","MASE"].iloc[0],i,s=40,color=teal if row.model=='specialist' else blue)
a.set_yticks(range(len(t)),t.model)
a.axvline(0,ls=':',color=red)
save('E01','分品类校正与结构模型的回测表现','相对 specialist 的 MASE 变化  /  线段为 95% 配对区块重抽区间，负值表示改善')
a=start()
joint=read('joint_compare').query("method=='rms' and level==0.95").dropna()
for i,j in enumerate(joint.itertuples()):
    a.bar(i,j.relative_width,color=teal if j.hit else red,width=.74)
a.set_xticks(range(0,len(joint),4),joint.origin.iloc[::4])
save('E02','五个起点共同遇到一次九月冲击','95% 联合带平均宽度除以点预测  /  红色表示路径漏判，横轴为预测起点')
axes=start(3)
t=read('bootstrap').query("input=='mail'")
for a,k,n in zip(axes,cats,names):
    rows=t[t.category==k]
    a.axvline(0,color=orange,ls=':')
    a.hlines(rows.lag,rows.low,rows.high,color=blue,lw=2.5)
    a.scatter(rows.estimate,rows.lag,color=[teal,blue,red])
    a.set_yticks([-1,0,1],['前导','同期','滞后'])
    a.set_ylim(-1.5,1.5)
    a.set_title(n)
save('E03','邮寄量的响应估计取决于时间假设','点为条件弹性，线段为 95% 区块重抽区间  /  前导项仅作安慰剂检验')
a=start()
bs=read('bounds_stress').groupby(['plan','spec']).floor.min().unstack()
for j,k in enumerate(['F95','candidate']):
    a.bar(np.arange(4)+j*.34,100*bs.loc[k,['fit','half','no_staff','no_page']],.33,label=['原推荐','收益候选'][j])
a.axhline(95,ls='--',color=red)
a.set_xticks(np.arange(4)+.17,['拟合弹性','弹性减半','客服效应归零','页数效应归零'])
a.legend(ncol=2,loc='lower left')
save('E04','高收益候选能守住月度底线吗？','最低月销售占基准的百分比  /  取两种响应中较低者，虚线为 95%')
axes=start(3)
for a,s,title in zip(axes,['all','late','July'],['全部 51 个起点','最后 15 个起点','4 个七月起点']):
    d=read('score4_'+s).set_index('model').loc[['media','specialist','rolling']]
    bars(a,['基线','固定','在线'],d.sMAPE)
    a.set_xlim(0,19)
    for i,v in enumerate(d.sMAPE):
        a.text(v+.25,i,f'{v:.2f}',va='center',fontsize=8)
    a.set_title(title)
save('F01','分品类模型的改善能否复现？','sMAPE（%）越低越好  /  固定组合参考过全期结果，在线方案只用当时已完成的窗口')
a=start()
z=read('dma_weights')
w=z[z.origin>='1993-12'].groupby('origin').mean(numeric_only=True).drop(columns='h')
keys=['media','anchored','hierarchy','cat','lgb','xgb']
v=w[keys].copy()
v['其他']=1-v.sum(axis=1)
a.stackplot(np.arange(len(v)),v.T.values,labels=v.columns,colors=[blue,teal,'#8462EA',orange,red,'#39C4F0','#d7e3f8'])
a.set_xticks(np.arange(0,len(v),10),v.index[::10])
a.set_ylim(0,1.22)
a.legend(loc='upper center',ncol=7,fontsize=8,frameon=False)
save('F02','动态模型权重的月度演变','15 个品类与步长组合的平均权重  /  每月只用刚刚兑现的观测更新')
pd.DataFrame(index,columns=['code','title','note']).to_csv('index.csv',index=False)
