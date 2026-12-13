"""在 V3 目录下运行 python archive.py results 。"""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import sys,shutil
import pandas as pd
from pypdf import PdfWriter

src=Path(sys.argv[1])
dest=Path('成果')
if not (src/'inputs.json').exists() or not (src/'验收.csv').exists():
    raise RuntimeError('需先完成验收')
dest.mkdir()
for path in src.rglob('*'):
    if not path.is_file() or path.suffix in ['.py','.jpg'] or 'cache' in path.parts:
        continue
    if path.name in ['feedback_raw.csv','feedback_events.csv','all_oof.csv','ablation_predictions.csv','grid.csv','nested.csv']:
        continue
    target=dest/path.relative_to(src)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(path,target)
pdf=PdfWriter()
for p in sorted((src/'charts').glob('*.pdf')):
    pdf.append(p,outline_item=p.stem)
assert len(pdf.pages)==28
pdf.write(dest/'V3.1图集.pdf')
v=pd.read_csv(src/'forecast/model.csv').set_index('model')
t=pd.read_csv(src/'policies.csv').set_index('policy')
rows=[]
for ver,name,plan in [('V1','equal',None),('V2','media','robust'),('V3','media','F95'),('V3.1','media','F95')]:
    rows.append([ver,name,v.loc[name,'MASE'],v.loc[name,'sMAPE'],plan,
        *([None]*4 if plan is None else t.loc[plan,['mean0','mean1','min0','worst']])])
pd.DataFrame(rows,columns=['版本','预测模型','MASE','sMAPE','配置','同期增量','滞后增量','同期最低月度比例','较低尾部增量']).to_csv(dest/'版本对照.csv',index=False,encoding='utf-8-sig')
with ZipFile('../V3.1.zip','x',compression=ZIP_DEFLATED) as z:
    for folder in ['','audit','response','allocation','forecast']:
        for f in Path(folder).glob('*.py'):
            z.write(f,Path('V3.1')/f)
    for f in [Path(i) for i in ['README.md','VERSION','requirements.txt','赛题追踪.csv','基线说明.txt']]+list(dest.rglob('*')):
        if f.is_file():
            z.write(f,Path('V3.1')/f)
