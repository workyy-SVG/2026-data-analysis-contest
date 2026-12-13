"""Rebuild V6 in the script directory."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
def verify_manifest(path):
    for line in path.read_text(encoding='utf8').splitlines():
        digest,name = line.split('  ',1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checksum mismatch: '+name)

if __name__=='__main__':
    verify_manifest(root/'baseline.sha256')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for stage in ['fit','refit','risk','causal','optimize','audit','dashboard']:
        print(stage,flush=True)
        subprocess.run([sys.executable,stage+'.py'],cwd=root,env=env,check=True)
    verify_manifest(root/'release.sha256')
    print('V6 verified')
