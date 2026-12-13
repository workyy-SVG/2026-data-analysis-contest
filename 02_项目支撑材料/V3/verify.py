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
check('24幅图',idx.code.nunique()==24)
for code in idx.code:
    for ext in ['png','600.png','jpg','svg','pdf']:
        f=Path('charts')/(code+'.'+ext)
        check(f.name,f.stat().st_size>1000)
        if ext.endswith(('jpg','png')):
            with Image.open(f) as im:
                im.verify()
check('离线图集',Path('V3.html').stat().st_size>100000)
result=pd.DataFrame({'检查':checks,'结果':'通过'})
result.to_csv('验收.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter('赛题追踪.xlsx',engine='openpyxl') as w:
    for label,t in [('赛题追踪',track),('检查',result),('回测',pd.read_csv('validation.csv')),('决策',pd.read_csv('policies.csv'))]:
        t.to_excel(w,sheet_name=label,index=False)
        sheet=w.sheets[label]
        sheet.freeze_panes='B2'
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width=min(56,max(15,max(len(str(cell.value))*2+2 for cell in col)))
print(len(checks),'项检查通过')
