# Descriptive coordinate readout only; its values do not enter planning.
from pathlib import Path
import numpy as np
r=Path(__file__).parent/'geometry'
a=np.load(r/'basis.npz');b=np.load(r/'grid.npz')
def design(x):return np.column_stack([x,np.ones(len(x))])
y=a['states'][:,:2].astype(float);x=b['x'];est=design(b['z'])@np.linalg.lstsq(design(a['z'][::20]),y,rcond=None)[0]
print('R2 pooled',1-((x-est)**2).sum()/((x-x.mean(0))**2).sum(),'RMSE per axis',np.sqrt(((x-est)**2).mean(0)))
