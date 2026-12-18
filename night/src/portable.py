"""Verify published primary numbers without MPS, external weights or torch."""
import numpy as np,csv
from pathlib import Path
base=Path(__file__).resolve().parents[1]
h=(np.loadtxt(base/'stats/tasks.csv',skiprows=1,delimiter=',')[:,1:]>0).reshape(-1,4,4)
assert len(h)==600
I=h.astype(int)@np.array([1,-1,-1,1]);rng=np.random.default_rng(129001)
means=[]
for i in range(100):means.append(I[rng.integers(len(h),size=(100,len(h)))].mean(1))
m=np.concatenate(means);print(h.sum(0));assert h.sum(0).tolist()==[[96,116,86,234],[262,337,314,538],[108,77,74,197],[109,275,398,469]]
for j,name in enumerate(['3073','3074','3072','lewm']):
 ci=np.percentile(m[:,j],[1.25,98.75] if j<2 else [2.5,97.5]);print(name,I[:,j].mean(),ci)
 if j<2:assert ci[0]>0
print('joint',I[:,:2].mean(),np.percentile(m[:,:2].mean(1),[2.5,97.5]))
with open(base/'runs/all.csv') as f:rows=list(csv.DictReader(f))
for run in sorted(set(r['directory'] for r in rows)):
 d=[r for r in rows if r['directory']==run];x=np.loadtxt(base/'paired'/(run+'.csv'),delimiter=',',skiprows=1);assert x.shape==(int(d[0]['tasks']),4+len(d));assert (x[:,4:].sum(0)==[int(r['hits']) for r in d]).all()
print('paired tables verified')
