"""在全新目录执行，失败时保留中间文件供诊断。"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=root.parents[1]/"01_竞赛题目与要求/2026年A题")
parser.add_argument("--out", type=Path, default=root/"results")
args = parser.parse_args()
data, out = args.data.resolve(), args.out.resolve()
if out.is_relative_to(data) or out.exists():
    parser.error("输出须为原始数据目录之外的新目录，请指定 --out")
files = []
for i in range(1,8):
    item, = data.glob(f"附件{i}_*")
    files.append(item)
def hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
before = hashes()
out.mkdir(parents=True)
for folder in ['','audit','forecast','response','allocation']:
    (out/folder).mkdir(exist_ok=True)
    for p in (root/folder).glob('*.py'):
        if p.name not in ['run_all.py','compare.py','charts.py']:
            shutil.copy(p,out/folder)
shutil.copy(root/'赛题追踪.csv',out)
env=dict(os.environ,XDG_CACHE_HOME=str(out/'cache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',A_CONTEST_DATA=str(data),MPLBACKEND='Agg')
for script in ['core','supplement','diagnostics','review','decision','studies','research','bounds','visual','dashboard','verify']:
    print(script,flush=True)
    subprocess.run([sys.executable,script+'.py',str(data)],cwd=out,env=env,check=True)
if before!=hashes():
    raise RuntimeError('输入文件发生变化')
(out/'inputs.json').write_text(json.dumps(before,ensure_ascii=False,indent=2),encoding='utf8')
print(out)
