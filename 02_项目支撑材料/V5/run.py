from pathlib import Path
import subprocess
import sys

for script in ['forecast','decision','stability','verify','chart']:
    subprocess.run([sys.executable,script+'.py'],check=True,cwd=Path(__file__).resolve().parent)
