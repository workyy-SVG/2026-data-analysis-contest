"""V10 clean rebuild. Publish only after checks succeed."""
import os,sys,subprocess,tempfile,shutil,hashlib,argparse
from pathlib import Path
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=root/'rebuilt')
dest=parser.parse_args().out.resolve()
if dest.exists():parser.error('请选择不存在的输出路径')
env=dict(os.environ,PYTHONUTF8="1",OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
def run(file,*args):
    print(file,flush=True)
    subprocess.run([sys.executable,str(root/file),*map(str,args)],env=env,check=True)
dest.parent.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    out=Path(tmp)/'results'
    out.mkdir()
    run('engine/V8/run.py','--out',out/'baseline')
    for name in ['decision','research','robust','atlas/build','verify']:
        run(name+'.py',out)
    out.rename(dest)
