from pathlib import Path
import hashlib,zipfile
root=Path('night');files=sorted([root/'models/raw/first.npz',*(root/'runs').rglob('*.npz'),*(root/'cem/out').rglob('*.npz')]);assert not any('tmp.npz' in f.name for f in files)
with open(root/'cache.sha256','w') as out:
 for file in files:
    with zipfile.ZipFile(file) as f:assert f.testzip() is None,file
    with file.open('rb') as f:print(hashlib.file_digest(f,'sha256').hexdigest(),file,sep='  ',file=out)
print(len(files),'npz CRC verified')
