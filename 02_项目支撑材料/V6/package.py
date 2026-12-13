from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root = Path(__file__).resolve().parent
with ZipFile(root.parent/'V6.zip','w',ZIP_DEFLATED) as z:
    for pattern in ['*.py','*.md','*.txt','*.sha256','viewer.html','frozen/*','inputs/*','results/*']:
        for path in sorted(root.glob(pattern)):
            z.write(path,'V6/'+path.relative_to(root).as_posix())
