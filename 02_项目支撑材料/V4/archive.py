"""在 V4 目录下运行 python archive.py results 。"""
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
assert len(pdf.pages)==30
pdf.write(dest/'V4图集.pdf')
pd.concat([pd.read_csv(src/f'score4_{key}.csv').assign(period=key) for key in ['all','late','July']]).to_csv(dest/'模型对照.csv',index=False,encoding='utf-8-sig')
with ZipFile('../V4.zip','x',compression=ZIP_DEFLATED) as z:
    for folder in ['','audit','response','allocation','forecast']:
        for f in Path(folder).glob('*.py'):
            z.write(f,Path('V4')/f)
    for f in [Path(i) for i in ['README.md','VERSION','requirements.txt','赛题追踪.csv','基线说明.txt']]+list(dest.rglob('*')):
        if f.is_file():
            z.write(f,Path('V4')/f)
