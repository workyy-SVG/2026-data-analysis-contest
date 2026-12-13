from pathlib import Path
import csv,json,re,sys
from PIL import Image
import pandas as pd
import numpy as np

data=Path(sys.argv[1])
checks=[]
def check(name,value):
    if not value:
        raise ValueError(name)
    checks.append(name)
tables=[]
for i in range(5,8):
    file,=Path('submission').glob(f'附件{i}*')
    t=pd.read_csv(file)
    expected=pd.read_csv(next(data.glob(f'附件{i}*')))
    check(f'附件{i} 模板',t.columns.equals(expected.columns) and t.DATE_.equals(expected.DATE_) and len(t)==5)
    check(f'附件{i} 有限值',np.isfinite(t.iloc[:,1:].values).all())
    if i<7:
        with file.open(encoding='utf-8-sig') as stream:
            rows=list(csv.reader(stream))[1:]
        check(f'附件{i} 两位小数',all(re.fullmatch(r'[0-9]+[.][0-9]{2}',v) for row in rows for v in row[1:]))
    tables.append(t)
a,b,c=tables
for k in a.columns[1:]:
    check(k+' 区间', (np.diff(np.array([b[k+'_lo95'],b[k+'_lo80'],a[k],b[k+'_hi80'],b[k+'_hi95']]),axis=0)>=0).all())
h=pd.read_excel(next(data.glob('附件1*.xlsx')),sheet_name='MonthlyData').dropna()
for k in c.columns[1:]:
    check(k+' 历史范围',c[k].between(h[k].min(),h[k].max()).all())
    if k!='print':
        check(k+' 整数',(c[k]%1==0).all())
for k in ['mail','print']:
    check(k+' 总量',c[k].sum()<=h[h.DATE_.isin(c.DATE_.str.replace('1998','1997'))][k].sum()+1e-7)
selected=pd.read_csv('plans.csv').query('policy=="F95"').drop(columns='policy').reset_index(drop=True)
pd.testing.assert_frame_equal(c,selected,check_dtype=False)
p=pd.read_csv('policies.csv').query('policy=="F95"').iloc[0]
check('两情景月度保底',min(p.min0,p.min1)>=.95 and p.capacity)
v=pd.read_csv('nested.csv')
check('外层回测',v.groupby('model').size().eq(765).all() and v.model.nunique()==17)
check('预测记录无重复',not v.duplicated(['origin','model','h','category']).any())
o=pd.read_csv('forecast/all_oof.csv')
check('原始候选完整',o.model.nunique()==93 and o.groupby('model').size().eq(765).all())
track=pd.read_csv('赛题追踪.csv',dtype=str)
check('14项证据',track.编号.nunique()==14 and all(Path(x).stat().st_size for x in track.证据))
idx=pd.read_csv('index.csv')
check('30幅图',idx.code.nunique()==30)
for code in idx.code:
    for ext in ['png','600.png','jpg','svg','pdf']:
        f=Path('charts')/(code+'.'+ext)
        check(f.name,f.stat().st_size>1000)
        if ext.endswith(('jpg','png')):
            with Image.open(f) as im:
                im.verify()
    for ext,size in [('png',(3840,2160)),('600.png',(5760,3240))]:
        with Image.open(f'charts/{code}.{ext}') as im:
            check(code+ext+'尺寸',im.size==size)
for code in ['B04','C03','C06','D02','D04','E04','F01']:
    with Image.open(f'charts/{code}.8K.png') as im:
        check(code+' 8K',im.size==(7680,4320))
q=pd.read_csv('quantiles.csv')
check('分位数排序',len(q)==780 and (np.diff(q.iloc[:,4:9],axis=1)>=0).all())
bs=pd.read_csv('bootstrap.csv')
check('重抽样有效次数',len(bs)==45 and bs.draws.min()>=900)
bounds=json.loads(Path('bounds.json').read_text())
check('上下界',bounds['F95']<=bounds['candidate']<=bounds['upper'])
tail=pd.read_csv('tail_candidate.csv')
for k in c.columns[1:]:
    check('候选范围 '+k,tail[k].between(h[k].min(),h[k].max()).all() and
          (k=='print' or (tail[k]%1==0).all()))
stress=pd.read_csv('bounds_stress.csv').query('spec=="fit" and plan=="candidate"')
check('候选下界复算',stress.floor.min()>=.95 and np.isclose(stress['tail'].min(),bounds['candidate']))
compare=pd.read_csv('joint_compare.csv').dropna()
check('联合带起点',compare.groupby(['method','level']).size().eq(28).all())
check('离线图集',Path('V4.html').stat().st_size>100000)
d=pd.read_csv('prefix4.csv')
bench=d[d.n.between(60,110)]
check('逐起点记录',bench.groupby('model').size().eq(765).all() and not bench[['pred','MASE','sMAPE']].isna().any().any())
check('所有预测正且有限',np.isfinite(d.pred).all() and d.pred.min()>0)
wt=pd.read_csv('dma_weights.csv').iloc[:,3:].values
check('权重归一化',np.allclose(wt.sum(1),1) and wt.min()>=0)
special=d[d.model=='specialist']
for k,m in zip(['men','women','jewel'],['lgb','hierarchy','staff']):
    check(k+'分支',np.allclose(special[special.category==k].pred,d[(d.category==k)&(d.model==m)].pred))
    check(k+'点预测复算',np.allclose(a[k],special[(special.category==k)&(special.n==115)].pred,atol=.005,rtol=0))
check('联合轨迹模拟',pd.read_csv('paths4.csv').shape==(10000,15))
check('实际回测与分支一致',np.allclose(pd.read_csv('forecast/selected_oof.csv').pred,bench[bench.model=='specialist'].pred))
result=pd.DataFrame({'检查':checks,'结果':'通过'})
result.to_csv('验收.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter('赛题追踪.xlsx',engine='openpyxl') as w:
    for label,t in [('赛题追踪',track),('检查',result),('回测',pd.read_csv('score4_all.csv')),('近期',pd.read_csv('score4_late.csv')),('同季',pd.read_csv('score4_July.csv')),('决策',pd.read_csv('policies.csv'))]:
        t.to_excel(w,sheet_name=label,index=False)
        sheet=w.sheets[label]
        sheet.freeze_panes='B2'
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width=min(56,max(15,max(len(str(cell.value))*2+2 for cell in col)))
print(len(checks),'项检查通过')
