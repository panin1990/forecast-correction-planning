import numpy as np,csv,sys
from pathlib import Path
root=Path('night/transfer');cache=root/'cache'
def check(name,h):
 z=np.load(cache/f'{name}{h}_fit.npz');V=z['V'];lam=z['lam'];w=(lam[0]/lam)**2;X=(z['x']-z['u']).astype(float);Y=(z['y']-z['v']).astype(float);A=X.T@X+np.float64(np.float32(.01))*np.eye(192);B=np.linalg.solve(A,X.T@Y);U=V[:,:4];b=np.linalg.solve(A,X.T@(Y@U));err=np.abs(B@U-b).max();diff=np.abs(z['w']@U-b).max();iv=np.linalg.inv(V);inv=np.abs(X@V@iv-X).max();assert inv<1e-8 and err<1e-7 and np.allclose(z['P'],V*np.sqrt(w));mass=[]
 for i in range(20):
    q=np.linalg.qr(np.random.default_rng(610000+i).normal(size=(192,4)))[0];mass.append(w@np.sum(q*q,axis=1)/w.sum())
 st=z['states'];ss=z['sstates'];assert len(np.unique(np.vstack([st[:,:4],ss[:,:4]]),axis=0))==1512
 return [name,h,err,diff,inv,*np.cumsum(w/w.sum())[:4],min(mass),np.mean(mass),max(mass),w.sum()**2/(w@w),np.exp(-np.sum(w/w.sum()*np.log(w/w.sum())))]
if __name__=='__main__':
 with open(root/'fits.csv','w') as fp:
    out=csv.writer(fp);out.writerow('model map direct_double direct_saved inverse top1 top2 top3 top4 random_min random_mean random_max PR entropy_dim'.split())
    for s in ('3073','3074'):
        for h in 'OUL':
            if (cache/f'{s}{h}_fit.npz').exists():r=check(s,h);out.writerow(r);print(*r[:2],*[round(x,7) for x in r[2:]])
