from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
src = root/"inputs"
out = root/'results'
out.mkdir(exist_ok=True)
C = ['men','women','jewel']
X = ['mail','page','phone','print','service']
events = pd.read_csv(src/'events.csv')
sales = events.pivot(index='origin', columns='category', values='sales')[C].values
assert sales.shape == (115,3)
N = np.arange(36,116)
months = (N[:,None]+np.arange(5))%12+1
pool = ['media','anchored','hierarchy','lgb','xgb','staff']
data = pd.read_csv(src/'prefix4.csv')
def cube(model, key='pred'):
    d = data[data.model==model].pivot(index=['n','h'],columns='category',values=key)
    assert d.index.equals(pd.MultiIndex.from_product([N,range(1,6)]))
    return d[C].values.reshape(-1,5,3)

actual = cube('media','y')
raw = np.stack([cube(m) for m in pool])
assert np.isfinite(raw).all() and raw.min()>0
for i,n in enumerate(N[:-5]):
    np.testing.assert_allclose(actual[i],sales[n:n+5])

o = (N>=60)&(N<=110)
dates = pd.read_csv(src/'reference.csv')[['DATE_']]
hist = events[events.category=='men'].sort_values('origin')[X].values
def sm(y,p):
    return 200*abs(y-p)/(y+p)
def save(rows,columns,name):
    pd.DataFrame(rows,columns=columns.split()).to_csv(out/(name+'.csv'),index=False)
def submit(num,df):
    template = next(src.glob(f'附件{num}*'))
    assert list(df.columns)==list(pd.read_csv(template).columns)
    df.to_csv(out/template.name,index=False,encoding='utf-8-sig',float_format='%.2f')
