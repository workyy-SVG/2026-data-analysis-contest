from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parent
target=root.parent/'V7.zip'
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for pattern in ['*.py','*.md','*.txt','*.sha256','viewer.html','raw/*.py','config/*','data/*','results/**/*']:
        for path in sorted(root.glob(pattern)):
            if path.is_file():
                z.write(path,'V7/'+path.relative_to(root).as_posix())
assert target.stat().st_size<20_000_000
with ZipFile(target) as z:
    assert z.testzip() is None
print(target,target.stat().st_size)
