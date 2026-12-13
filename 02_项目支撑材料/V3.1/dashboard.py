from pathlib import Path
import json,base64
import pandas as pd
def table(path):
    return pd.read_csv(path).round(5).to_dict('records')
charts=table('index.csv')
for item in charts:
    item['data']=base64.b64encode(Path('charts/'+item['code']+'.jpg').read_bytes()).decode()
data=dict(charts=charts,stress=table('bounds_stress.csv'),bounds=json.loads(Path('bounds.json').read_text()),forecasts=table('forecast/future_candidates.csv'),
    ci=table(next(Path('submission').glob('附件6*'))),plans=table('plans.csv'),
    policies=table('policies.csv'),scores=table('forecast/model.csv'),events=table('september.csv'))
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>V3.1 · 邮购零售研究</title>
<style>
body{margin:auto;max-width:1060px;padding:4vw;background:linear-gradient(125deg,#e1f6ff,#f4f4ff 50%,#dbfbef);color:#17365d;font:16px/1.7 system-ui}
small{color:#007b74;letter-spacing:.13em;font-weight:700}
h1{margin:.2em 0;font-size:clamp(24px,4vw,40px)}section{box-shadow:0 12px 50px #2244770d;background:white;border-radius:22px;padding:2.5%;margin:20px 0;overflow:auto}
select{padding:9px;border:1px solid #b9cbd4;color:#17365d;background:white;border-radius:8px;max-width:100%;font-size:16px;margin:5px}
img{width:100%}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:7px;border-bottom:1px solid #e2ebf0}th{background:#edf5f4}td:first-child,th:first-child{text-align:left}
h2{margin:0 0 10px;font-size:21px}b{color:#008579}
button{font:inherit;color:white;background:#2864de;border:0;border-radius:10px;cursor:pointer;padding:6px 12px}
#stats{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}
#stats div{background:#215dda;color:white;flex:1;min-width:155px;border-radius:16px;padding:18px}
#stats div:nth-child(2){background:#007f78}#stats div:last-child{background:#7347d5}
strong{display:block;font-size:28px}
</style>
<small>A  /  1998 · 08 — 12　　V3.1.0</small><h1>邮购零售 · 销售与经营决策</h1>
截至 1998 年 7 月的历史数据　 /　金额沿用原始单位　 /　离线分析
<div id="stats"></div><section><h2>01　研究图集</h2><select id="chart" aria-label="图表"></select><button onclick="turn(-1)">上一幅</button> <button onclick="turn(1)">下一幅</button><img id="picture"></section>
<section><h2>02　未来五个月</h2><select id="cat" aria-label="品类"></select><select id="model" aria-label="模型"></select><select id="level" aria-label="区间"><option>80</option><option selected>95</option></select> %
<div id="forecast"></div></section>
<section><h2>03　经营方案压力测试</h2><select id="plan" aria-label="配置"></select><select id="lag" aria-label="响应时间"><option value="0">同期</option><option value="1">滞后一期</option></select>
<div id="policy"></div>尾部增量取最差六条历史误差路径的平均。保底比例约束情景均值，实际销售仍可能低于该值。</section>
<section><h2>04　九月事件对照</h2><select id="year" aria-label="年份"></select><div id="eventTable"></div>同比同时变化仅反映关联。</section>
<section><h2>05　新候选与 F95 的敏感性</h2>
<select id="stress" aria-label="弹性情景"><option value="fit">拟合弹性</option><option value="half">弹性减半</option><option value="no_staff">客服效应归零</option><option value="no_page">页数效应归零</option></select>
<div id="comparison"></div>最低月度比例为模拟结果。高收益候选仅供研究，正式附件仍采用 F95。</section>
<script>
const d=DATASET, el=id=>document.getElementById(id), val=id=>el(id).value
function fill(id,items,v){for(const [key,label] of items)el(id).add(new Option(label,key));el(id).value=v}
fill('chart',d.charts.map(x=>[x.code,x.code+'　'+x.title]),'C06')
fill('cat',[['men','男装'],['women','女装'],['jewel','珠宝']],'men')
fill('model',d.scores.map(x=>[x.model,x.model]),'media')
fill('plan',d.policies.map((x,i)=>[x.policy,['基准','名义','V2 稳健','原月度保底','90% 保底','95% 保底 · 推荐','98% 保底','100% 保底'][i]]),'F95')
fill('year',Array.from({length:9},(_,i)=>[1989+i,1989+i]),1997)
function fmt(x){return x==null?'—':x.toLocaleString('zh-CN',{maximumFractionDigits:2})}
function table(h,rows){return '<table><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>').join('')+'</table>'}
function turn(n){let c=el('chart');c.selectedIndex=(c.selectedIndex+n+c.length)%c.length;show()}
el('stats').innerHTML=[['滚动起点',51],['全品类 sMAPE',fmt(d.scores.find(x=>x.model==='media').sMAPE)+'%'],['候选相对上界差距',fmt(100*d.bounds.gap)+'%']].map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('')
function show(){
el('comparison').innerHTML=table(['方案','响应','平均增量','尾部增量','最低月度 %'],d.stress.filter(x=>x.spec===val('stress')).map(x=>[x.plan==='candidate'?'高收益候选':'F95',x.lag?'滞后':'同期',x.mean,x.tail,100*x.floor]))
const c=d.charts.find(x=>x.code===val('chart'))
el('picture').src='data:image/jpeg;base64,'+c.data;el('picture').alt=c.title
const k=val('cat'),m=val('model'),q=val('level'),s=d.scores.find(x=>x.model===m)
el('level').disabled=m!=='media'
el('forecast').innerHTML='<p>全部品类历史 MASE　<b>'+s.MASE+'</b>　sMAPE　<b>'+fmt(s.sMAPE)+'%</b>　仅正式模型 media 提供区间</p>'+table(['月份','点预测','下限','上限'],d.forecasts.filter(t=>t.category===k&&t.model===m).map(t=>[7+t.h,t.pred,...['lo','hi'].map(z=>m==='media'?d.ci[t.h-1][k+'_'+z+q]:null)]))
const a=val('plan'),j=val('lag'),p=d.policies.find(x=>x.policy===a)
el('policy').innerHTML='<p>平均增量　<b>'+fmt(p['mean'+j])+'</b>　尾部增量　<b>'+fmt(p['tail'+j])+'</b></p>'+table(['月份','邮寄','页数','线路','广告','客服','模拟销售'],d.plans.filter(t=>t.policy===a).map((t,i)=>[8+i,t.mail,t.page,t.phone,t.print,t.service,p['m'+j+'_'+(8+i)]]))
el('eventTable').innerHTML=table(['品类','销售','销售同比 %','邮寄量','反馈记录'],d.events.filter(t=>t.origin===val('year')+'-09').map(t=>[t.category,t.sales,t.sales_yoy==null?null:t.sales_yoy*100,t.mail,t.record_count]))
}
document.onchange=show;show()
</script></html>"""
data['events']=pd.read_csv('september.csv')[['origin','category','sales','sales_yoy','mail','record_count']].astype(object).where(lambda a:a.notna(),None).to_dict('records')
Path('V3.1.html').write_text(html.replace('DATASET',json.dumps(data,allow_nan=False,ensure_ascii=False)),encoding='utf8')
