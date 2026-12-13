from zipfile import ZipFile, ZIP_DEFLATED
from forecast import root,src,out

with ZipFile(root.parent/'V5.zip','w',ZIP_DEFLATED) as z:
    for p in [*root.glob('*.py'),root/'README.md',root/'requirements.txt',*out.glob('*')]:
        z.write(p,'V5/'+str(p.relative_to(root)))
    for p in [src/'prefix4.csv',src/'events.csv',src/'response/response.csv',src/'allocation/reference.csv',*(src/'submission').glob('附件*.csv')]:
        z.write(p,'V5/inputs/'+str(p.relative_to(src)))
