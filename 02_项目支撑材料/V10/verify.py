"""Standalone release checks. Python assertions must be enabled."""
import sys,hashlib,re,json
from pathlib import Path
if not __debug__:raise RuntimeError('Do not disable assertions')
if len(sys.argv)==1:sys.argv.append(str(Path(__file__).resolve().parent/'results'))
from core import *
from PIL import Image
from pypdf import PdfReader
from decimal import Decimal
def load(k):return pd.read_csv(out/(k+'.csv'))
def sha(p):
    b=p.read_bytes()
    if p.suffix.lower() in ['.txt','.csv','.json']:b=b.replace(bytes([13,10]),bytes([10]))
    return hashlib.sha256(b).hexdigest()
locked=json.loads((root/'locked.json').read_text(encoding='utf8'))
for name,digest in locked['inputs'].items():
    assert sha(root/'engine/V7/data'/name)==digest,name
for name,digest in locked['outputs'].items():
    assert sha(out/name)==digest,('release mismatch',name)
for k in [5,6,7]:
    f,=out.glob(f'附件{k}*')
    t=pd.read_csv(next((root/'engine/V7/data').glob(f'附件{k}*')))
    d=pd.read_csv(f)
    assert d.columns.equals(t.columns) and d.DATE_.equals(t.DATE_) and len(d)==5
    for row in f.read_text(encoding='utf-8-sig').splitlines()[1:]:
        for j,v in enumerate(row.split(',')[1:]):
            assert re.fullmatch(r'\d+\.\d{2}' if k!=7 or j==3 else r'\d+',v)
    if k<7:
        assert sha(f)==sha(src/f.name)

    if k==5:points=d[C].values
    if k==6:
        for j,c in enumerate(C):
            arr=np.c_[d[c+'_lo95'],d[c+'_lo80'],points[:,j],d[c+'_hi80'],d[c+'_hi95']]
            assert (np.diff(arr,axis=1)>=0).all() and arr.min()>0
z=d[X].values
assert (z>=hist.min(0)).all() and (z<=hist.max(0)).all()
for j in [0,3]:
    assert sum(map(Decimal,map(str,z[:,j])))<=sum(map(Decimal,map(str,hist[103:108,j])))
    v=load('certificate')
    v=v[v.resource==X[j]]
    assert len(v)==5 and v.curvature_upper.max()<0 and v['last'].min()>=max(0,v.next.max())-1e-8
    np.testing.assert_allclose(v.total_grid,z[:,j].sum()*(100 if j==3 else 1))
trade=load('tradeoff').set_index('plan')
m=load('monthly').query("plan=='official'")
np.testing.assert_allclose(m[['new_'+c for c in X]],z)
np.testing.assert_allclose(m.gain.sum(),trade.loc['official','mean'])
np.testing.assert_allclose(m.gain.sum(),load('single').gain.sum())
assert trade.loc['official','mean']>trade.loc['expected','mean']
np.testing.assert_allclose(sm(actual[o],pred[o]).mean(),locked['sMAPE'],atol=1e-8)
assert len(load('stress_v10'))==24
assert len(load('scores_v10'))==80
assert len(load('final_oof'))==765
np.testing.assert_allclose(points,pred[-1].round(2))
assert np.isfinite(load('stress_v10').select_dtypes('number')).all().all()
assert len(load('final_ablation'))==17
trace=load('nested_trace')
assert (trace.n-trace.last_train>=5).all()
a=out/'atlas'
assert len(PdfReader(a/'V10-Atlas.pdf').pages)==20
assert len(list(a.glob('*.svg')))==20
for svg in a.glob('*.svg'):
    assert Image.open(svg.with_suffix('.png')).size==(3840,2160)
assert "V10" in (a/'index.html').read_text()
# Verify the monthly contributions against independently reconstructed weights.
ref=hist[103:108]
b=pd.read_csv(old/'response/response.csv')
elastic=[b[b.spec==s].pivot(index='input',columns='category',values='estimate').loc[X,C].values for s in ['current','lag1']]
base=pred[-1]*np.exp(np.log(ref/np.median([hist[-k:5-k] for k in (12,24,36)],axis=0))@elastic[0])
w=base.copy()
w[1]*=1-(1-np.array([.2,.6,.5]))/52
for j,key in enumerate(X):
    def val(x):
        result=0
        for lag,e in enumerate(elastic):
            response=np.expm1(np.log(x/ref[:,j])[:,:,None]*e[j])
            result=result+np.pad((response[:,:5-lag]*w[lag:]).sum(2),((0,0),(0,lag)))*5/12
        return result
    xx=z[:,j][None]
    g=val(xx)
    np.testing.assert_allclose(g.sum(),load('single').set_index('resource').loc[key,'gain'],atol=1e-6)
    if j not in (0,3):
        domain=np.arange(hist[:,j].min(),hist[:,j].max()+1)[:,None]
        assert (val(domain)<=g+1e-7).all()
        price=load('costs').set_index('resource').loc[key,'upper']
        assert (val(domain)-price*domain<=g-price*xx+1e-6).all()
    else:
        unit=.01 if j==3 else 1
        down=(g-val(xx-unit))/unit
        up=(val(xx+unit)-g)/unit
        assert down[xx>hist[:,j].min()].min()+1e-7>=up[xx<hist[:,j].max()].max()
        np.testing.assert_allclose(down[xx>hist[:,j].min()].min(),load('costs').set_index('resource').loc[key,'upper'],rtol=1e-6)
print('V10 verified',out)
