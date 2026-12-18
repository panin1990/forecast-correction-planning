import csv,numpy as np
from pathlib import Path
p=Path('night');folder=p/'paired';folder.mkdir(exist_ok=True)
with open(p/'runs/all.csv') as f:rows=list(csv.DictReader(f))
for run in sorted(set(r['directory'] for r in rows)):
 d=[r for r in rows if r['directory']==run];root=p/('cem/out' if run in ('cem4x64','fixed256') else 'runs')/run;z=np.load(root/('s%d.npz'%(int(d[0]['stages'])-1)));h=z['hit'];xy=z['xy'].reshape(len(h),4)
 with open(folder/(run+'.csv'),'w') as out:
    w=csv.writer(out);w.writerow(['x','y','gx','gy']+[r['column'] for r in d]);w.writerows([*a,*b] for a,b in zip(xy,h.astype(int)))
