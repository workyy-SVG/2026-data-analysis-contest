"""24 幅中文图与离线浏览器。"""
import json,base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties,findfont

font=FontProperties(fname=findfont(FontProperties(family=['Noto Sans CJK JP','Microsoft YaHei','PingFang SC','SimHei']),fallback_to_default=False))
navy,teal,orange,red='#17365D','#008579','#D68B28','#C04448'
colors=[navy,teal,orange,red]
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
    fig,ax=plt.subplots(1,n,figsize=(9,4.65),squeeze=False)
    fig.subplots_adjust(left=.16,right=.96,top=.72,bottom=.16,wspace=.39)
    for a in ax[0]:
        a.set_axisbelow(True)
        a.grid(axis='y',color='#e2ebf0',lw=.65)
    return ax[0][0] if n==1 else ax[0]
def save(code,title,note):
    fig.text(.055,.89,code,color=teal,size=15,weight='bold')
    fig.text(.14,.89,title,size=17,weight='bold')
    fig.text(.055,.815,note,size=10)
    fig.text(.055,.038,'A   /   邮购零售研究      ·      V3.0.0',color='#607989',size=9)
    for ext,dpi in [('png',300),('svg',100),('pdf',100),('600.png',600)]:
        fig.savefig(out/(code+'.'+ext),dpi=dpi,bbox_inches='tight',pad_inches=.15)
    fig.savefig(out/(code+'.jpg'),dpi=125,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    index.append([code,title,note])
def bars(a,labels,values):
    a.barh(labels,values,color=[teal if v>=0 else red for v in values],height=.62)
    a.axvline(0,color=navy,lw=.7)
def heat(a,t,fmt='.0f',div=False):
    a.grid(False)
    im=a.imshow(t,aspect='auto',cmap='RdBu_r' if div else 'YlGnBu',**({'vmin':-1,'vmax':1} if div else {}))
    a.set_xticks(range(len(t.columns)),t.columns)
    a.set_yticks(range(len(t)),t.index)
    for (i,j),v in np.ndenumerate(t.values):
        if np.isfinite(v):
            a.text(j,i,format(v,fmt),ha='center',va='center',fontsize=9,
                color='white' if im.norm(v)>.72 or (div and v<-.5) else navy)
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
    a.barh(i,[j-4],color=navy)
    a.barh(i,4,left=j-4,color='#cfdae4')
    a.barh(i,5,left=j,color=teal)
a.set_yticks(range(5),sorted(f.origin.unique())[12::10][:4]+[f.origin.max()])
save('C01','滚动验证如何隔离未来信息','横轴为月序  /  深蓝为已结算起点，灰色为隔离期，绿色为五个月预测窗口')
a=start()
val=read('validation')
t=val[val['sample']=='all'].nsmallest(10,'MASE').iloc[::-1]
a.scatter(t.MASE,t.model,color=teal)
a.hlines(t.model,t.MASE.min()-.001,t.MASE,color=teal)
save('C02','历史回测表现靠前的十种方案','V3 对照组  /  横轴为平均 MASE，越小越好，微小差异不代表显著优势')
a=start()
heat(a,matrix(f.groupby('target').sMAPE.mean()))
save('C03','预测误差集中在哪些月份？','单元格为同一目标月跨起点及品类的平均 sMAPE（%）  /  留白为无回测')
a=start()
for k,n in zip(cats,names): a.plot(f[f.category==k].groupby('h').sMAPE.mean(),'o-',label=n)
a.set_xticks(range(1,6))
a.legend()
save('C04','预测步长与平均相对误差','横轴为向前预测的月数  /  纵轴为 sMAPE（%）')
a=start()
v=read('nested')
sel=['seasonal_naive','equal','media','ad_only','pick0','blend0']
a.boxplot([v[v.model==k].groupby('origin').MASE.mean() for k in sel],tick_labels=sel,orientation='horizontal')
save('C05','模型在不同起点的误差分布','51 个起点的平均 MASE  /  箱体为中间 50%，圆圈为箱须以外的起点')
point=pd.read_csv(next(Path('submission').glob('附件5*')))
ci=pd.read_csv(next(Path('submission').glob('附件6*')))
axes=start(3)
for a,k,n in zip(axes,cats,names):
    y=e[e.category==k].sales.values[-19:]/1e4
    a.plot(range(-18,1),y)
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
for i,(k,n) in enumerate(zip(['base','nominal','robust','F95'],['基准','名义','V2 稳健','V3 推荐'])):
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
a.bar(['合计'],gain.sum(),color=navy)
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
pd.DataFrame(index,columns=['code','title','note']).to_csv('index.csv',index=False)
