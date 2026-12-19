import numpy as np
from pathlib import Path
root=Path('night/spectral');cache=root/'cache';betas=np.arange(7)*.5

def grid(a,b,v,lam):
    s={('raw','none',0):(a*a).sum(-1),('raw','full',0):(b*b).sum(-1)}
    x=a@v;y=b@v;iv=np.linalg.inv(v)
    for k in range(1,5):
        d=a+(y-x)[...,:k]@iv[:k]
        s['raw','partial',k]=(d*d).sum(-1)
    xx=x*x;yy=y*y;W=(lam[:,None]/lam[0])**(-betas);u=xx@W;t=yy@W
    for j,beta in enumerate(betas):
        s[beta,'none',0]=u[...,j];s[beta,'full',0]=t[...,j]
        r=np.cumsum(xx[...,:4]*W[:4,j],axis=-1);q=np.cumsum(yy[...,:4]*W[:4,j],axis=-1)
        for k in range(1,5):
            s[beta,'partial',k]=u[...,j]-r[...,k-1]+q[...,k-1]
            s[beta,'trunc',k]=r[...,k-1];s[beta,'both',k]=q[...,k-1]
    return s

def scores(p,g,f):
    q=(p-f['u'])@f['w']+f['v'];return grid(p-g[:,None],q-g[:,None],f['V'],f['lam'])

def fitdata(name):
    z=np.load('night/runs/'+name+'/fit.npz');return {k:z[k].astype(float) for k in ['u','v','w','V','lam']}
