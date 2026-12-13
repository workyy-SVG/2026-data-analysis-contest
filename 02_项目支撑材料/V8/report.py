from common import *
import hashlib,re
from scipy.stats import norm
old=out/'V7'
for num in [5,6,7]:
    f=next(out.glob(f'附件{num}*'))
    df=pd.read_csv(f)
    assert df.DATE_.equals(dates.DATE_) and df.columns.equals(pd.read_csv(old/f.name).columns)
    for row in f.read_text(encoding='utf-8-sig').splitlines()[1:]:
        for j,v in enumerate(row.split(',')[1:]):
            assert re.fullmatch(r'\d+\.\d{2}' if num!=7 or j==3 else r'\d+',v)
pd.testing.assert_frame_equal(df,pd.read_csv(out/'balanced.csv'))
z=pd.read_csv(old/'causal.csv')
z['p']=2*norm.sf(abs(z.estimate)*3.92/(z.hi-z.lo))
def adjust(p):
    r=p.sort_values()
    return (r*len(r)/np.arange(1,len(r)+1))[::-1].cummin().clip(upper=1).reindex(p.index)
z['BH_approx']=z.groupby('test').p.transform(adjust)
z.to_csv(out/'sensitivity.csv',index=False)
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
blue,green,orange='#2563eb','#009986','#eb5634'
fig,axes=plt.subplots(2,2,figsize=(16,9),facecolor='#f3f7fd')
fig.subplots_adjust(left=.085,right=.96,top=.82,bottom=.09,wspace=.28,hspace=.48)
fig.text(.07,.91,'V8    /    预测稳定性与经营风险',size=24,weight='bold',color='#163462')
fig.text(.07,.86,'51 个滚动起点   ·   9 月仅 4 个独立月份   ·   渠道反转为模拟情景，未估计发生概率',size=13)
a,b,c,d=axes.flat
for ax in axes.flat:
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
e=pd.read_csv(out/'september.csv').groupby('year')[['V7','V8']].mean()
e.plot.bar(ax=a,color=[blue,green],rot=0)
a.set(xlabel='',title='9 月分年误差   /   sMAPE (%)')
for bar in a.containers:
    a.bar_label(bar,fmt='%.2f',fontsize=9)
a.set_ylim(0,98)
m=pd.read_csv(out/'comparison.csv',index_col=0)
for label,color in zip(m.index,[blue,green]):
    b.plot(range(1,6),m.loc[label,'h1':'h5'],marker='o',color=color,label=label)
b.set(title='各预测步长误差   /   sMAPE (%)',xticks=range(1,6),xlabel='预测步长（月）')
b.legend()
r=pd.read_csv(out/'frontier.csv',index_col=0)
for key,name,color in zip(['balanced','protected','guard'],['原配置','V8 平衡','高保护'],[blue,green,orange]):
    c.plot(range(6),100*r.loc[key,'normal':'five'],marker='o',label=name,color=color)
    d.scatter(r.loc[key,'mean'],r.loc[key,'tail'],s=95,color=color)
    d.annotate(name,(r.loc[key,'mean'],r.loc[key,'tail']),xytext=(7,3),textcoords='offset points')
c.set(title='各反转数量下最低月销售比 (%)',xlabel='反转渠道数')
c.legend(ncol=3)
d.set(title='模拟销售增量   /   同一 V8 预测基准',xlabel='平均增量',ylabel='最差 5% 平均增量',xlim=(8900,11800),ylim=(3400,5700))
for ext in ['png','svg','pdf']:
    fig.savefig(out/('V8.'+ext),dpi=240)
from optimize import validate,check_plan,tailcut,base,ref,beta
import json
from itertools import product
plans={'protected':('V8 平衡',out/'balanced.csv'),'guard':('高保护',out/'guard.csv'),
       'expected8':('纯期望',out/'expected.csv'),'balanced':('V7 平衡',old/'balanced.csv'),
       'safe':('V7 保守',old/'safe.csv'),'growth':('V7 进取',old/'growth.csv')}
mixed=pd.read_csv(out/'mixed.csv')
payload={}
for key,(title,path) in plans.items():
    frame=pd.read_csv(path)
    plan=frame[X].values
    check_plan(plan)
    g,floor=validate(plan)
    worst=[]
    for count in range(6):
        ratios=[]
        for lag,b in enumerate(beta):
            for sign in product([1,-1],repeat=5):
                if sign.count(-1)!=count:
                    continue
                effect=sum((plan[:,i,None]/ref[:,i,None])**(sign[i]*b[i])-1 for i in range(5))
                ratios.extend(((base[lag:]*(1+effect[:5-lag])).sum(1)/base[lag:].sum(1)).tolist())
        worst.append(min(ratios))
    if key!='expected8':
        np.testing.assert_allclose(worst,mixed[mixed.plan==key].groupby('reversed').ratio.min())
    payload[title]=[round(g.mean(),1),round(tailcut(g)@g,1),np.round(100*np.array(worst),2).tolist(),frame.values.tolist()]
assert min(payload['高保护'][2][1:2])>=95
for q in [.8,.95]:
    def quality(folder):
        v=pd.read_csv(folder/'coverage.csv')
        return v[v.q==q].groupby('method').mean(numeric_only=True)
    pre,post=quality(old),quality(out)
    for k in ['marginal','joint']:
        assert post.loc[k,'joint']>=pre.loc[k,'joint']
        assert post.loc[k,'marginal']>=pre.loc[k,'marginal']
        assert post.loc[k,'winkler']<=pre.loc[k,'winkler']+1e-7
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V8 · 经营决策</title>
<style>body{max-width:1080px;margin:auto;padding:4%;font:16px/1.6 system-ui;color:#153153;background:#f3f7fd}section,img{background:white;border-radius:18px;width:100%;box-sizing:border-box}section{padding:3%;overflow:auto}b{color:#007a69;font-size:1.35em}table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:8px;border-bottom:1px solid #dce6f4}select{font:inherit;padding:6px;border:1px solid #98b9ed;border-radius:6px}header{color:#225cd8;font-weight:bold}a{color:#1655c8}</style>
<header>V8　 /　 1998 年 8—12 月</header><h1>经营方案压力测试</h1>
<section><label>资源方案　<select id="plan"></select></label>　<label>反转渠道数　<select id="count"></select></label>
<p id="stats"></p><table><thead><tr><th>月份<th>mail<th>page<th>phone<th>print<th>service<tbody id="rows"></table>
<p>所有配置均按 V8 预测重算。增量为相对参考配置的模拟销售额，尾部取最差 5% 的均值。最低月销售比取指定反转数量下各渠道组合、当期和滞后一期的最差结果。纯期望方案未施加反转保护。</p></section>
<h2>滚动回测与风险取舍</h2><img src="V8.png" alt="分年9月误差、各步长预测误差和风险收益对比">
<p>80% 区间沿用 V7 校准结果。95% 联合统计带命中 23/28，历史筛选的投影带不能保证未来覆盖。</p>
<a href="V7/index.html">查看 V7 原始看板</a>　<a href="sensitivity.csv">营销多重检验</a>　<a href="costs.csv">成本临界值</a>
<script>const data=DATA,p=document.querySelector('#plan'),n=document.querySelector('#count');
for(const key of Object.keys(data))p.add(new Option(key,key));
for(let k=0;k<=5;k++)n.add(new Option(k,k));n.value=1;
function show(){const [avg,tail,r,rows]=data[p.value];
document.querySelector('#stats').innerHTML='平均增量 <b>'+avg+'</b>　尾部增量 <b>'+tail+'</b>　最低月销售比 <b>'+r[n.value].toFixed(2)+'%</b>';
document.querySelector('#rows').innerHTML=rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')}
p.onchange=n.onchange=show;show()</script></html>"""
(out/'index.html').write_text(html.replace('DATA',json.dumps(payload,ensure_ascii=False)),encoding='utf8')
files=sorted(f for f in out.iterdir() if f.suffix in ['.csv','.npy','.html'])
(out/'release.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))
