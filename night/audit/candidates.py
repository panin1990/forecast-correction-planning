from geo_check import geodesic
import csv,numpy as np
from scipy.stats import rankdata
raw=np.load('night/models/raw/first.npz');end=raw['end'];goal=raw['xy'][:,1];dist=np.vstack([geodesic(e.reshape(-1,2),np.repeat(g,64,axis=0)).reshape(-1,64) for e,g in zip(np.split(end,20),np.split(goal,20))]);delta=raw['geod']-dist
assert np.isfinite(dist).all()
print('changed', (abs(delta)>1.e-3).sum(),delta.min(),delta.max())
with open('night/audit/candidates.csv','w') as out:
 w=csv.writer(out);w.writerow(['name','arm','rho','nregret','selected_distance'])
 for name in ['3073','3074','3072','lewm']:
  z=np.load('night/runs/'+name+'/s0.npz');s=z['scores'];assert s.shape==(600,4,64);r=rankdata(dist,axis=1)-32.5
  for j,arm in enumerate('ABCD'):
   p=rankdata(s[:,j],axis=1)-32.5;rho=(p*r).sum(1)/np.linalg.norm(p,axis=1)/np.linalg.norm(r,axis=1);x=dist[np.arange(600),z['picks'][:,j]];reg=(x-dist.min(1))/np.ptp(dist,axis=1);w.writerow([name,arm,rho.mean(),reg.mean(),x.mean()]);print(name,arm,round(rho.mean(),3),round(reg.mean(),3))
