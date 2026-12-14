"""V8. Run from an empty directory using only the seven contest inputs and model settings."""
from pathlib import Path
import argparse,hashlib,sys,shutil,os,subprocess,json,tempfile
here=Path(__file__).resolve().parent
root=here.parent/'V7'
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=root/'data')
parser.add_argument('--out',type=Path,default=here/'rebuilt')
args=parser.parse_args()
data=args.data.resolve()
dest=args.out.resolve()
if dest.exists():
    parser.error('请选择尚不存在的 --out 目录，以免覆盖已有结果。')
files=[]
for i in range(1,8):
    path,=data.glob(f'附件{i}_*')
    files.append(path)
def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
before=hashes()
env=dict(os.environ,PYTHONHASHSEED='0',A_CONTEST_DATA=str(data),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
         MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
dest.parent.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
    w=Path(temp)
    for sub in ['audit','response','results','inputs']:
        (w/sub).mkdir()
    for p in [*root.glob('*.py'),root/'viewer.html']:
        shutil.copy(p,w)
    shutil.copytree(root/'config',w/'config')
    shutil.copy(root/'raw/model.py',w/'response')
    shutil.copy(root/'raw/anomalies.py',w/'audit')
    def run(script,*args,cwd=w):
        print('>>>',Path(script).name,flush=True)
        subprocess.run([sys.executable,str(script),*map(str,args)],cwd=cwd,env=env,check=True)
    run(root/'raw/audit.py','--data',data,'--out',w/'audit')
    run('response/model.py')
    run('audit/anomalies.py')
    run(root/'raw/train.py',data,cwd=w/'inputs')
    for stage in ['prepare','fit','refit','risk','causal','optimize','economics','evidence','audit','dashboard']:
        run(stage+'.py',*([data] if stage=='prepare' else []))
    assert hashes()==before
    for sub in ['audit','response']:
        shutil.copytree(w/sub,w/'results'/sub,ignore=shutil.ignore_patterns('*.py','feedback_raw.csv','feedback_events.csv'))
    for f in ['reference.csv','weights.csv']:
        shutil.copy(w/'inputs'/f,w/'results')
    (w/'results/source.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf8')
    if (root/'release.sha256').exists():
        for line in (root/'release.sha256').read_text().splitlines():
            digest,name=line.split('  ',1)
            if hashlib.sha256((w/'results'/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('复现差异 '+name)
    for name in ['upgrade','guard','sales','report']:
        shutil.copy(here/(name+'.py'),w)
        run(name+'.py')
    assert hashes()==before
    shutil.copy(w/'inputs'/'prefix4.csv',w/'results')
    (w/'results').rename(dest)
print('V8 OK',dest)
