"""Standalone checks, independent of temporary training files."""
import hashlib,sys
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else root/'results'
for f,manifest in [(folder,folder/'release.sha256'),(folder/'V7',root.parent/'V7'/'release.sha256')]:
    for line in manifest.read_text().splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((f/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
def read(name):
    return pd.read_csv(folder/(name+'.csv'))
p=np.load(folder/'forecast.npy')
o=np.load(folder/'V7'/'forecast.npy')
assert p.shape==o.shape==(80,5,3) and (p>0).all()
d=read('V7/component_oof')
cats=['men','women','jewel']
def cube(k,col='pred'):
    return d[d.model==k].pivot(index=['n','h'],columns='category',values=col)[cats].values.reshape(51,5,3)
y=cube('media','y')
a=np.stack([cube(m)[:,:,i] for i,m in enumerate(['xgb','anchored','staff'])],2)
sep=(np.arange(60,111)[:,None]+np.arange(5))%12==8
a[sep]=cube('media')[sep]
np.testing.assert_allclose(p[24:75],np.sqrt(o[24:75]*a))
e=200*abs(y-p[24:75])/(y+p[24:75])
np.testing.assert_allclose([e.mean(),e[-15:].mean(),e[sep].mean()],read('comparison').iloc[1][['sMAPE','recent','September']].to_numpy(float))
for i in [5,6,7]:
    file,=folder.glob('附件%d*'%i)
    doc=pd.read_csv(file)
    assert len(doc)==5 and doc.columns.equals(pd.read_csv(folder/'V7'/file.name).columns)
    assert doc.DATE_.equals(read('V7/reference').DATE_)
    assert np.all(doc.values[:,1:]>0)
    if i==5:
        np.testing.assert_allclose(doc[cats].values,p[-1].round(2))
    if i==6:
        for j,c in enumerate(cats):
            z=doc[[c+'_lo95',c+'_lo80',c+'_hi80',c+'_hi95']].values
            assert (np.diff(z,axis=1)>=0).all()
            assert ((z[:,1]<=p[-1,:,j])&(z[:,2]>=p[-1,:,j])).all()
    if i==7:
        pd.testing.assert_frame_equal(doc,read('balanced'))
r=read('frontier').set_index('plan')
assert (r.loc['protected']>=r.loc['balanced']-1e-7).all()
assert r.loc['guard','one']>=.95 and r.loc['guard','five']>=.96
assert read('mixed').groupby('plan').size().eq(64).all()
assert len(read('costs'))==10 and read('costs').upper.gt(0).all()
assert Image.open(folder/'V8.png').size==(3840,2160)
print('V8 verified',folder)
