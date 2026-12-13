"""Audit the date convention and test execution bands using the fitted A4 model."""
from pathlib import Path
import csv
import re
import sys
import os
from datetime import datetime
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
data=Path(sys.argv[1]).resolve()
os.environ['A_CONTEST_DATA']=str(data)
sys.path.insert(0,str(root/'allocation'))
from allocate import solve, dd, X, UNIT, CAP

with next(data.glob('附件2*.csv')).open(encoding='utf-8-sig') as f:
    feedback=list(csv.DictReader(f))
slash=[r['date'] for r in feedback if '/' in r['date']]
pairs=[list(map(int,s.split('/')[:2])) for s in slash]
for s in slash:
    datetime.strptime(s,'%m/%d/%Y')
text=next(data.glob('附件4*.txt')).read_text(encoding='utf-8-sig')
bodies=[' '.join(b.split()) for b in re.findall(r'【\d{4}年第[1-4]季度市场观察】\s*([^【]*)',text)]
codes=list(dict.fromkeys(bodies))
sequence=[codes.index(b) for b in bodies]
audit=pd.DataFrame([dict(slash_rows=len(slash),first_max=max(a for a,b in pairs),second_max=max(b for a,b in pairs),
    both_at_most_12=sum(a<=12 and b<=12 for a,b in pairs),quarter_count=len(sequence),
    cycle_matches=sum(k==(i+i//4)%4 for i,k in enumerate(sequence)))])
audit.to_csv(root/'supplement_audit.csv',index=False)
history=pd.read_excel(next(data.glob('附件1*.xlsx')),sheet_name='MonthlyData').dropna()
ref=np.rint(pd.read_csv(root/'allocation/reference.csv')[X].values/UNIT).astype(int)
summary=pd.read_json(root/'allocation/summary.json',typ='series')
anchor=np.array(summary.anchors)/UNIT
sales=np.array(summary.base_by_category)
beta=dd(pd.read_csv(root/'response/response.csv'),'current')
result=[]
for band in [.1,.2,.3]:
    low=np.maximum(np.rint(history[X].min().values/UNIT),np.ceil(anchor*(1-band)-1.e-7)).astype(int)
    high=np.minimum(np.rint(history[X].max().values/UNIT),np.floor(anchor*(1+band)+1.e-7)).astype(int)
    feasible=(low<=high).all() and (low[:,CAP].sum(0)<=ref[:,CAP].sum(0)).all()
    row=dict(band=band,feasible=feasible,min_mail=low[:,0].sum(),min_print=low[:,3].sum()*.01)
    if feasible:
        plan,_,gain=solve(sales,beta,ref,low,high)
        assert (plan>=low).all() and (plan<=high).all()
        assert (plan[:,CAP].sum(0)<=ref[:,CAP].sum(0)).all()
        row.update(sep_mail=plan[1,0],gain=gain.sum(),total=sales.sum()+gain.sum())
    result.append(row)
pd.DataFrame(result).to_csv(root/'supplement_bands.csv',index=False)
print(audit.to_string(index=False))
print(pd.DataFrame(result).to_string(index=False))
