from forecast import out
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':13,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#122e51','axes.titleweight':'bold','axes.titlepad':14})
f,ax = plt.subplots(2,2,figsize=(16,9),facecolor='#f5f9ff')
f.subplots_adjust(left=.075,right=.96,top=.83,bottom=.11,hspace=.55,wspace=.23)
f.text(.06,.92,'V5    /    预测误差与经营风险',fontsize=24,weight='bold')
f.text(.945,.925,'历史滚动评估   ·   非独立测试',ha='right')
a,b,c,d = ax.flatten()
colors = ['#2365df','#08a898','#f96642']
s = pd.read_csv(out/'scores.csv')
for i,(m,label) in enumerate(zip(['V4','rolling','V5'],['V4 事后','V4 滚动','V5'])):
    v = s[s.model==m].set_index('slice').loc[['all','recent','July','jewel'],'sMAPE']
    a.bar_label(a.bar(np.arange(4)+.29*i,v,.27,color=colors[i],label=label),fmt='%.2f',fontsize=8)
a.set_xticks(np.arange(4)+.29,['全部','最近15期','7月起点','珠宝'])
a.set_ylim(0,23)
a.legend(ncol=3,frameon=False,fontsize=10)
a.set_title('01   滚动预测误差   /   sMAPE %',loc='left')
t = pd.read_csv(out/'September.csv').query("model=='V5'").groupby(['year','category']).sMAPE.mean().unstack()
for i,key in enumerate(['men','women','jewel']):
    b.plot(t.index,t[key],color=colors[i],marker='o',lw=2,label=['男装','女装','珠宝'][i])
b.set_xticks(t.index)
b.legend(frameon=False,ncol=3,fontsize=10,loc='upper left')
b.set_title('02   9 月误差   /   同年多起点平均 sMAPE %',loc='left')
u = pd.read_csv(out/'coverage.csv').query('q==.95')
for i,k in enumerate(['stress','joint']):
    h = u[u.type==k]
    c.scatter(h.n,[i]*len(h),c=np.where(h.joint==1,colors[1],colors[2]),s=75)
c.set_yticks([0,1],['压力情景','统计带'])
c.set_ylim(-.7,1.7)
c.set_xlabel('历史起点编号   ·   橙色表示至少一项未覆盖')
c.set_title('03   每个起点同时覆盖 15 项的情况',loc='left')
v = pd.read_csv(out/'comparison.csv')
d.bar_label(d.barh(['去年同期','V4','V5'],v.edges,color=['#adc5ec',colors[0],colors[2]]),padding=6)
d.set_xlim(0,10)
d.set_title('04   触及历史边界的配置数   /   共 25 项',loc='left')
f.savefig(out/'overview.png',dpi=240)
from forecast import C,X,events,src
from matplotlib.ticker import PercentFormatter
grid = pd.read_csv(out/'grid.csv',index_col=0)
choices = grid[grid.eligible]
best = v.iloc[-1]
fig,panels = plt.subplots(2,3,figsize=(16,9),facecolor='#f5f9ff')
fig.subplots_adjust(left=.075,right=.96,top=.81,bottom=.12,hspace=.6,wspace=.35)
fig.text(.06,.92,'V5    /    五个月的销售预测与资源取舍',fontsize=23,weight='bold')
fig.text(.06,.86,'上排为 1998 年 8—12 月逐项预测区间，单位为万。下排为同一响应假设下的配置模拟。',fontsize=13)
band = pd.read_csv(out/'bands.csv').query("type=='marginal'")
point = pd.read_csv(next(out.glob('附件5*')))
old = pd.read_csv(next((src/'submission').glob('附件5*')))
x = np.arange(8,13)
for ax,key,title in zip(panels[0],C,['男装','女装','珠宝']):
    for q,alpha in [(.95,.12),(.8,.3)]:
        line = band[(band.category==key)&(band.q==q)]
        ax.fill_between(x,line.lo/1e4,line.hi/1e4,color=colors[0],alpha=alpha,label=f'{q:.0%}')
    ax.plot(x,old[key]/1e4,'--',color=colors[0],label='V4')
    ax.plot(x,point[key]/1e4,'o-',color=colors[2],label='V5')
    ax.set_title(title,loc='left')
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
panels[0,0].legend(ncol=2,fontsize=9,frameon=False)
ax,b,c = panels[1]
ax.scatter(choices.floor,choices.worst,s=9,color=colors[1],alpha=.5)
ax.scatter(best.floor,best.worst,marker='*',color=colors[2],s=170)
ax.xaxis.set_major_formatter(PercentFormatter(1,1))
ax.set_title('可行方案  /  星号为推荐',loc='left')
ax.set_xlabel('最低月均销售比')
ax.set_ylabel('最弱情景增量')
b.barh(['同期','V4','V5'],100*v.floor,color=['#adc5ec',colors[0],colors[2]])
b.bar_label(b.containers[0],fmt='%.2f%%',fontsize=11,padding=5)
b.set_xlim(0,125)
b.set_title('最低月均销售比',loc='left')
plan = pd.read_csv(next(out.glob('附件7*')))[X]
heat = ((plan-events[X].min())/(events[X].max()-events[X].min())).values.T
c.imshow(heat,cmap='Blues',vmin=0,vmax=1,aspect='auto')
for (i,j),value in np.ndenumerate(heat):
    c.text(j,i,f'{value:.0%}',ha='center',va='center',fontsize=10,color='white' if value>.55 else '#143455')
c.set_xticks(range(5),x)
c.set_yticks(range(5),X)
c.set_title('配置在历史范围内的位置',loc='left')
fig.savefig(out/'decision.png',dpi=240)
from matplotlib.backends.backend_pdf import PdfPages
with PdfPages(out/'V5.pdf') as pdf:
    pdf.savefig(f)
    pdf.savefig(fig)

# A self-contained viewer with a live feasibility filter.
import base64
images = ['data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode() for name in ['overview.png','decision.png']]
cols = ['floor','worst','gain0_full','phone_total','margin']+[f'{k}_{m}' for m in x for k in X]
records = choices.sort_values(['worst','phone_total'],ascending=[False,True])[cols].to_json(orient='records')
page = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V5 · 经营模拟</title><style>body{max-width:1120px;margin:auto;padding:3%;font:16px/1.7 system-ui;color:#123254;background:#f5f9ff}
img,section{width:100%;border-radius:16px}section{background:white;padding:3%;box-sizing:border-box;overflow:auto}
input{accent-color:#136cff}strong{color:#1264d4}td,th{padding:6px 15px;border-bottom:1px solid #e3edfa;text-align:right}table{width:100%}small{color:#47617a}</style>
<h1>V5　经营情景模拟</h1><section>月均销售比下限 <input id="ratio" type="range" min="960" max="980" value="960"> <strong id="value"></strong>　
电话资源总量上限 <input id="limit" type="range" min="215" max="235" value="235"> <strong id="count"></strong>
<p id="summary"></p><div id="plan"></div><small>只在已通过约束的方案中筛选。零响应下销售增量为零。调节不会改变保存的附件。</small></section>
<img src="IMAGE1" alt="预测与决策"><img src="IMAGE2" alt="历史验证"><script>
const data=RECORDS, el=id=>document.getElementById(id)
function render(){
let f=el('ratio').value/1000,n=+el('limit').value
el('value').textContent=(100*f).toFixed(1)+'%'
el('count').textContent=n
let hits=data.filter(d=>d.floor>=f && d.phone_total<=n), d=hits[0]
el('summary').textContent=d?hits.length+' 组可行　｜　最弱非零响应情景增量 '+d.worst.toFixed(1)+'　｜　当期完整响应增量 '+d.gain0_full.toFixed(1):'当前条件下无可行方案'
let keys=['mail','page','phone','print','service']
el('plan').innerHTML=d?'<table><tr><th>月份</th>'+keys.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+[8,9,10,11,12].map(m=>'<tr><td>'+m+' 月</td>'+keys.map(k=>'<td>'+d[k+'_'+m]+'</td>').join('')+'</tr>').join('')+'</table>':''
}
document.oninput=render;render()</script></html>"""
(out/'index.html').write_text(page.replace('RECORDS',records).replace('IMAGE1',images[1]).replace('IMAGE2',images[0]),encoding='utf8')
