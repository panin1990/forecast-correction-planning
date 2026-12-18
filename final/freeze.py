import numpy as np, torch, hashlib
from pathlib import Path
s=np.load('sadl.npz');x,y=[torch.tensor(s[k][:512]) for k in ('p','y')];u,v=x.mean(0),y.mean(0);g=(x-u).double();w=torch.linalg.solve(g.T@g+.01*torch.eye(192),g.T@(y-v).double()).float()
for name,t in [('u',u),('v',v),('W',w)]:
 p=Path('final/'+name+'.npy');np.save(p,t.numpy());print(p,hashlib.sha256(p.read_bytes()).hexdigest())
