from pathlib import Path
import numpy as np,pandas as pd,sys
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
src=out/'baseline'
old=src/'V7'
C=['men','women','jewel']
X=['mail','page','phone','print','service']
frame=pd.read_excel(next((root/'engine/V7/data').glob('附件1*')),sheet_name='MonthlyData').iloc[:115]
hist=frame[X].values
sales=frame[C].values
pred=np.load(src/'forecast.npy')
N=np.arange(36,116)
o=(N>=60)&(N<=110)
actual=np.full_like(pred,np.nan)
actual[:75]=sales[N[:75,None]+np.arange(5)]
def sm(y,p):return 200*abs(y-p)/(y+p)
def save(rows,cols,key):pd.DataFrame(rows,columns=cols.split()).to_csv(out/(key+'.csv'),index=False)
