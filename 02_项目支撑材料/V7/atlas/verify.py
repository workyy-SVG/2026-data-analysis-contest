from pathlib import Path
from PIL import Image
from pypdf import PdfReader
import hashlib,pandas as pd,numpy as np
import xml.etree.ElementTree as ET
base=Path(__file__).resolve().parent
for line in (base.parent/'release.sha256').read_text().splitlines():
    sha,file=line.split('  ',1)
    assert hashlib.sha256((base.parent/'results'/file).read_bytes()).hexdigest()==sha
assert len(PdfReader(base/'V7-Atlas.pdf').pages)==12
for key in 'flow forest terrain rain shap calendar fan coverage frontier response parallel waterfall'.split():
    assert ET.parse(base/(key+'.svg')).getroot().tag.endswith('svg')
    assert Image.open(base/(key+'.png')).size==(3840,2160)
    if key in ['terrain','frontier','response']:
        assert Image.open(base/(key+'-8K.png')).size==(7680,4320)
d=pd.read_csv(base/'candidates.csv')
assert len(d)==768 and d.pareto.sum()==52
assert np.load(base/'tree.npy').shape==(765,31)
print('V7 and atlas verified')
