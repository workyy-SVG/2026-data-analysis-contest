from common import *
import base64,json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#152f51',
 'axes.titleweight':'bold','axes.titlepad':12,'axes.unicode_minus':False,'svg.fonttype':'path'})
blue,green,orange,purple,ink = '#2465EB','#00a78e','#fa653a','#8152df','#173256'
colors = [blue,green,orange,purple]
def read(name):
    return pd.read_csv(out/(name+'.csv'))
def sheet(title,caption):
    f,a = plt.subplots(2,2,figsize=(16,9),facecolor='#f3f7fd')
    f.subplots_adjust(left=.105,right=.953,top=.80,bottom=.10,hspace=.57,wspace=.32)
    f.text(.07,.91,title,fontsize=24,weight='bold')
    f.text(.07,.855,caption,fontsize=13)
    for panel in a.flat:
        panel.tick_params(length=0,pad=6)
        panel.set_axisbelow(True)
    return f,a.ravel()
def title(ax,text):
    ax.set_title(text,loc='left',fontsize=14)
def export(f,name):
    pdf.savefig(f)
    f.savefig(out/(name+'.png'),dpi=240)
    f.savefig(out/(name+'.svg'))
    plt.close(f)
def heat(ax,z,x,y,fmt='.1f'):
    ax.imshow(z,aspect='auto',cmap='Blues',vmin=0)
    ax.set_xticks(range(len(x)),x)
    ax.set_yticks(range(len(y)),y)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,format(v,fmt),color='white' if v>.55*z.max() else ink,ha='center',va='center')
pdf = PdfPages(out/'V7.pdf')
f,(a,b,c,d)=sheet('01   /   多源信息审计','附件 2—4   ·   以资料在预测起点可获得为前提   ·   每次仅加入指定数据源')
meta=json.loads((root/'audit/audit.json').read_text(encoding='utf8'))
steps=meta['sequential']
title(a,'客户反馈   /   逐步清洗后保留条数')
v=[meta['raw']]+[r['retained'] for r in steps]
a.bar_label(a.barh(range(len(v)),v,color=[blue]+[green]*(len(v)-1)),padding=4,fontsize=9)
a.set_yticks(range(len(v)),['原始记录']+[r['rule'][:9] for r in steps],fontsize=9)
a.invert_yaxis();a.set_xlim(0,1200)
title(b,'已结束活动   /   近三个月覆盖比例')
for j,key in enumerate(C):
    b.plot(np.arange(115),events[events.category==key].activity,lw=1.3,color=colors[j],label=['男装','女装','珠宝'][j])
b.legend(ncol=3,frameon=False,fontsize=9);b.set_xlabel('月份序号，0 为 1989 年 1 月')
title(c,'季度市场观察   /   同类文本段数')
cnt=meta['market_text_counts']
c.bar_label(c.bar(range(1,len(cnt)+1),cnt,color=colors),padding=3);c.set_ylim(0,max(cnt)+2);c.set_xticks(range(1,len(cnt)+1))
title(d,'最终模型消融   /   sMAPE 变化，百分点')
t=read('final_ablation').iloc[1:]
d.axvline(0,color=ink,ls=':',lw=1)
d.errorbar(t.delta,range(4),xerr=[t.delta-t.lo,t.hi-t.delta],fmt='o',color=blue,capsize=4)
d.set_yticks(range(4),['反馈','活动','市场','全部'])
d.set_xlabel('右侧表示误差增加，线段为分块重抽 95% 区间')
export(f,'sources')
f,(a,b,c,d)=sheet('02   /   销售结构与营销响应','趋势与季节性由历史观测分解   ·   回归弹性表示条件关联，无法独立识别因果方向')
comp=pd.read_csv(root/'response/components.csv')
title(a,'各品类趋势   /   首月为 100')
title(b,'月度季节指数   /   1 为基准')
title(c,'同期弹性与 95% 区间')
resp=pd.read_csv(src/'response.csv')
for j,k in enumerate(C):
    z=comp[comp.category==k]
    a.plot(np.arange(len(z)),100*z.trend/z.trend.iloc[0],color=colors[j],label=['男装','女装','珠宝'][j],lw=2)
    b.plot(range(1,13),z.season_index.iloc[:12],'.-',color=colors[j])
    t=resp[(resp.category==k)&(resp.spec=='current')].set_index('input').loc[X]
    c.errorbar(t.estimate,np.arange(5)+.2*(j-1),xerr=[t.estimate-t.lo95,t.hi95-t.estimate],fmt='.',color=colors[j],capsize=2)
a.legend(ncol=3,frameon=False);a.set_xlabel('月份序号')
b.set_xticks(range(1,13));b.axhline(1,ls=':',color=ink)
c.axvline(0,ls=':',color=ink);c.set_yticks(range(5),X)
title(d,'控制趋势、季节和投入后   /   偏相关')
m=np.eye(3)
for row in read('pairs').itertuples():
    i,j=C.index(row.first),C.index(row.second)
    m[i,j]=m[j,i]=row.partial_corr
labels=['男装','女装','珠宝']
heat(d,m,labels,labels,'.2f')
export(f,'structure')

f,(a,b,c,d) = sheet('03   /   预测验证','历史滚动回测   ·   51 个重叠起点   ·   V4 为事后选模，V7 沿用 V5 点预测')
title(a,'模型对照   /   sMAPE %，越低越好')
s = read('scores').query("slice=='all'").set_index('model').loc[['V4','V7','nested','rolling']]
a.bar_label(a.barh(['V4','V5 / V7','嵌套选模','原滚动'],s.sMAPE,color=[purple,green,orange,blue]),fmt='%.2f',padding=5)
a.set_xlim(0,16);a.invert_yaxis()
title(b,'动态组合权重   /   珠宝基线')
# Rebuild the baseline weights, independent of the experimental selector.
w = pd.read_csv(src/'weights.csv')
b.stackplot(N,w[[k+'_jewel' for k in pool]].values.T,labels=pool,colors=colors+['#ffba3a','#4cc4ee'])
b.set_yticks(np.arange(0,1.01,.2));b.set_ylim(0,1.3);b.set_xlim(36,115)
b.legend(ncol=3,loc='upper left',fontsize=9,frameon=False)
b.yaxis.set_major_formatter(PercentFormatter(1));b.set_xlabel('起点编号')
title(c,'分品类与预测步长   /   sMAPE %')
pred = np.load(out/'forecast.npy')
heat(c,sm(actual[o],pred[o]).mean(0).T,range(1,6),['男装','女装','珠宝'])
title(d,'9 月销售冲击   /   同年多起点平均 sMAPE %')
e = read('events_review').query('month==9').groupby(['year','category']).sMAPE.mean().unstack()
for j,k in enumerate(C):
    d.plot(e.index,e[k],marker='o',color=colors[j],lw=2,label=['男装','女装','珠宝'][j])
d.set_xticks(e.index);d.legend(frameon=False,ncol=3,loc='upper left')
export(f,'validation')
f,(a,b,c,d) = sheet('04   /   不确定性与营销敏感性','95% 档   ·   联合命中要求五个月、三个品类同时落入区间   ·   路径投影经历史筛选，压力情景不作统计保证')
title(a,'联合命中   /   橙色为失手')
cov = read('coverage').query('q==.95')
candidate = read('calibration_search').query("transform=='asymmetric' and order==2 and q==.95").copy()
candidate['method']='candidate'
cov = pd.concat([cov,candidate],ignore_index=True)
methods = ['bootstrap','joint','candidate','stress']
labels = ['重抽样','原统计带','路径投影','压力情景']
for i,k in enumerate(methods):
    z = cov[cov.method==k]
    a.scatter(z.n,[i]*len(z),c=np.where(z.joint,green,orange),s=50)
    a.text(112,i,f'{z.joint.sum()}/28',va='center')
a.set_yticks(range(4),labels);a.set_xlim(82,116);a.set_ylim(-.6,3.6);a.set_xlabel('历史起点编号')
title(b,'区间代价   /   平均全宽占预测值比例')
b.bar_label(b.barh(labels,100*cov.groupby('method').relative_width.mean().loc[methods],color=colors),fmt='%.1f%%',padding=5)
b.set_xlim(0,320)
title(c,'珠宝预测   /   逐项区间，单位为万')
z = read('bands').query("category=='jewel' and method=='marginal'")
for q,opacity in [(.95,.14),(.8,.32)]:
    t = z[z.q==q]
    c.fill_between(t.h+7,t.lo/1e4,t.hi/1e4,alpha=opacity,color=blue,label=f'{q:.0%}')
c.plot(range(8,13),pred[-1,:,2]/1e4,'o-',color=blue,label='预测')
c.set_xticks(range(8,13));c.legend(frameon=False,ncol=3)
title(d,'遗漏变量敏感性   /   等强度偏 R² 阈值')
rv = read('causal').query("test=='current'").pivot(index='category',columns='input',values='RV').loc[C,X]
heat(d,rv.values,X,['男装','女装','珠宝'],'.1%')
export(f,'risk')
f,(a,b,c,d) = sheet('05   /   经营方案取舍','624 个等权模拟情景，另设反向约束   ·   增量相对去年同期配置   ·   仅对给定离散档位报告最优性差距')
pol = read('policies')
names = ['保守','平衡','进取','V5']
title(a,'模拟均值与最差 5% 平均增量')
for j,r in enumerate(pol.itertuples()):
    a.scatter(r.mean,r.tail,s=95,color=colors[j])
    a.annotate(names[j],(r.mean,r.tail),xytext=[(-32,-14),(8,-14),(7,3),(7,3)][j],textcoords='offset points')
a.set_xlim(5200,12400);a.set_ylim(0,5100);a.set_xlabel('平均增量');a.set_ylabel('尾部增量')
title(b,'求解收敛   /   上下界相对差距')
trace = read('trace')
for j,k in enumerate(pol.plan[:3]):
    t = trace[trace.plan==k]
    b.semilogy(t.iteration+1,np.maximum(t.gap*100,.0001),'.-',color=colors[j],label=names[j])
b.axhline(.1,ls=':',color=ink);b.legend(frameon=False,ncol=3)
b.set_xlabel('切平面轮次');b.set_ylabel('差距 %，显示下限 0.0001')
title(c,'平衡方案   /   历史最小值到最大值的相对位置')
z = read('balanced')[X].values
heat(c,((z-hist.min(0))/np.ptp(hist,axis=0)).T,range(8,13),X,'.1%')
title(d,'压力测试   /   最低月均销售比')
v = read('adverse').query("response=='reverse'").groupby('plan').floor.min().loc[pol.plan]
for i,(label,values) in enumerate([('原响应',pol.floor),('响应反向',v)]):
    d.bar_label(d.bar(np.arange(4)+i*.36,100*values,.35,color=[green,orange][i],label=label),fmt='%.2f',fontsize=9)
d.set_xticks(np.arange(4)+.18,names);d.set_ylim(0,119);d.legend(ncol=2,frameon=False,fontsize=9,loc='upper right')
export(f,'policies')
f,(a,b,c,d)=sheet('06   /   资源决策与成本边界','成本以销售额等价值表示   ·   单项变动时其他单位成本设为零   ·   每项阈值仅适用于既定档位和约束')
title(a,'只调一项   /   模拟平均销售增量')
s=read('single')
a.bar_label(a.barh(s.resource,s.gain,color=[green]+[blue]*4),fmt='%.0f',padding=4)
a.invert_yaxis();a.set_xlim(0,s.gain.max()*1.2)
title(b,'最优方案保持不变的单位成本上限')
t=read('costs').pivot(index='resource',columns='objective',values='upper').loc[X]
for j,key in enumerate(['expected','balanced']):
    b.scatter(t[key],range(5),label=['纯期望','平衡'][j],color=colors[j],s=60)
b.set_xscale('log');b.set_yticks(range(5),X);b.legend(frameon=False,ncol=2,loc='upper right')
b.set_ylim(-.5,5.25);b.set_xlabel('对数刻度')
title(c,'平衡方案   /   月度销售增量分解')
v=read('monthly').query("plan=='balanced'")
pos=np.zeros(5);neg=pos.copy()
for j,key in enumerate(X):
    arr=v['gain_'+key].values
    c.bar(v.month,arr,bottom=np.where(arr>=0,pos,neg),color=(colors+['#ffbe3b'])[j],label=key)
    pos+=arr.clip(min=0);neg+=arr.clip(max=0)
c.plot(v.month,v.gain,'o-',color=ink,lw=1.4)
c.legend(frameon=False,ncol=5,fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.28))
title(d,'收益与月度保障   /   圆点为最低月均销售比')
q=read('tradeoff')
d.bar(range(4),q['mean'],color=colors,width=.6)
d.set_xticks(range(4),['纯期望','保守','平衡','进取']);d.set_ylabel('模拟平均增量')
r=d.twinx();r.plot(range(4),q.floor,'o--',color=ink);r.set_ylim(.84,1.01);r.yaxis.set_major_formatter(PercentFormatter(1))
export(f,'economics')

pdf.close()
v = read('adverse').query("response=='reverse'").groupby('plan').floor.min()
payload = {}
for label,r in zip(names,pol.to_dict('records')):
    key = r['plan']
    plan = read(key) if key!='V5' else pd.read_csv(root/'config/reference_policy.csv')
    payload[label] = dict(rows=plan.values.tolist(),mean=r['mean'],tail=r['tail'],floor=r['floor'],reverse=v.loc[key],
                          gap=None if key=='V5' else r['gap'])
html = (root/'viewer.html').read_text(encoding='utf8').replace('DATA_HERE',json.dumps(payload,ensure_ascii=False,allow_nan=False))
for k in ['sources','structure','validation','risk','policies','economics']:
    html = html.replace('IMG_'+k,base64.b64encode((out/(k+'.png')).read_bytes()).decode())
(out/'index.html').write_text(html,encoding='utf8')
