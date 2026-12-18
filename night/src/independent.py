import numpy as np
from pathlib import Path
rows=[]
for name in ['3073','3074','3072','lewm']:
 p=Path('night/runs')/name
 if not (p/'s5.npz').exists():continue
 h=np.zeros((600,4),bool)
 for i in range(6):
  y=np.load(p/f's{i}.npz');a=y['paths'];assert np.array_equal(np.isnan(a[:,:,0,0]),h)
  h|=(np.linalg.norm(a[:,:,1:]-y['xy'][:,None,None,1],axis=3)<16).any(2)
  assert np.array_equal(y['hit'],h)
  if not i:q=y['xy'][:,0,None,:];assert (a[:,:,0]==q).all()
  else:assert (a[:,:,0][valid]==q[valid]).all()
  q=a[:,:,-1];valid=~h
 v=h@[1,-1,-1,1];print(name,h.sum(0),v.mean(),np.percentile(v[np.random.default_rng(129001).integers(len(h),size=(10000,len(h)))].mean(1),[1.25,98.75]))
 if name in ['3073','3074']:rows.append(v)
if len(rows)==2:
 v=np.mean(rows,0);print('pair',v.mean(),np.percentile(v[np.random.default_rng(129001).integers(len(v),size=(10000,len(v)))].mean(1),[2.5,97.5]))
