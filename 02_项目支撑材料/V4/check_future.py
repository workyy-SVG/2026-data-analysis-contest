"""Optional end-to-end perturbation test: python check_future.py DATA RESULTS."""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
data,results=map(lambda s:Path(s).resolve(),sys.argv[1:])
ref=pd.read_csv(results/'prefix4.csv')
expected=pd.read_csv(results/'dma_weights.csv')
for cutoff in [60,90,110]:
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        x=pd.read_excel(next(data.glob('附件1*.xlsx')),sheet_name='MonthlyData')
        for field in ['men','women','jewel','mail','page','phone','print','service']:
            x[field]=x[field].astype(float)
            x.loc[cutoff:114,field]*=np.linspace(.55,1.7,115-cutoff)
        x.to_excel(work/'附件1_probe.xlsx',sheet_name='MonthlyData',index=False)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        # Only the portion before the perturbation is relevant to the comparison.
        from unittest.mock import patch
        import runpy
        class Finished(Exception): pass
        saved={}
        def capture(frame,name,*args,**kwargs):
            saved[name]=frame.copy()
            if name=='dma_weights.csv':
                raise Finished
        try:
            with patch.object(pd.DataFrame,'to_csv',capture),patch.object(sys,'argv',['experiment.py',tmp]),patch.dict(os.environ,env):
                runpy.run_path(str(root/'experiment.py'))
        except Finished:
            pass
        keys=['model','n','h','category']
        def before(d):
            return d[d.n<=cutoff].set_index(keys).sort_index().pred
        pd.testing.assert_series_equal(before(saved['prefix4.csv']),before(ref),rtol=1e-9,atol=1e-8)
        rows=(cutoff-35)*15
        pd.testing.assert_frame_equal(saved['dma_weights.csv'].iloc[:rows],expected.iloc[:rows],rtol=1e-9,atol=1e-8)
        assert not np.allclose(saved['prefix4.csv'].pred.values,ref.pred.values)
        print(cutoff,'OK',flush=True)
