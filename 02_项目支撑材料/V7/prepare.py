from pathlib import Path
import shutil,sys
import pandas as pd
root=Path(__file__).resolve().parent
src=root/'inputs'
data=Path(sys.argv[1])
x=pd.read_excel(next(data.glob('附件1_*.xlsx')),sheet_name='MonthlyData')
assert len(x)==120 and x.iloc[:115].notna().all().all() and x.drop(columns='DATE_').iloc[115:].isna().all().all()
for i,name in enumerate(['预测结果','区间结果','配置方案'],5):
    path,=data.glob(f'附件{i}_*.csv')
    d=pd.read_csv(path)
    assert d.DATE_.tolist()==x.DATE_.tolist()[-5:]
    shutil.copyfile(path,src/f'附件{i}_{name}.csv')
ref=x.iloc[103:108][['DATE_','mail','page','phone','print','service']].copy()
ref['DATE_']=x.DATE_.values[-5:]
ref.to_csv(src/'reference.csv',index=False)
shutil.copy(root/'audit/model_panel.csv',src/'events.csv')
shutil.copy(root/'response/response.csv',src/'response.csv')
# Store candidate metrics by horizon and category from the same 51 origins.
archive=pd.read_csv(src/'prefix4.csv')
valid=archive[archive.n.between(60,110)]
valid.groupby(['model','category','h'])[['MASE','sMAPE']].mean().to_csv(root/'results/by_horizon.csv')
valid.groupby('model')[['MASE','sMAPE']].mean().to_csv(root/'results/all_models.csv')
valid[valid.model.isin(['media','hierarchy','anchored','xgb','lgb','staff','GP','kalman0.01'])].to_csv(root/'results/component_oof.csv',index=False)
