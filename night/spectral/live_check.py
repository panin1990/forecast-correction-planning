import csv
from grid import *

def check(name,w):
    ref=Path('night/runs')/name;before=None;active=None
    for t in range(6):
        z=np.load(cache/f'{name}_{t}.npz');r=np.load(ref/f's{t}.npz');names=list(z['names']);p=z['picks'];hit=z['hit']
        if before is not None:assert np.array_equal(before,z['start']) and np.array_equal(active,p>=0)
        else:assert np.array_equal(z['start'][:,0],r['xy'][:128,0])
        assert (p<64).all() and np.isfinite(z['pos']).all();before=z['pos'];active=~hit
        sel=[names.index(x) for x in ['raw/none/0','raw/full/0','2.0/none/0','2.0/full/0']]
        print(name,t,'discrepancies',np.sum(p[:,sel]!=r['picks'][:128],0),np.sum(hit[:,sel]!=r['hit'][:128],0))
    boot=np.random.default_rng(311220).integers(0,128,(10000,128));out=hit.astype(float)
    for i,k in enumerate(names):
        b,q,j=k.split('/');base=out[:,names.index(b+'/none/0')];full=out[:,names.index(b+'/full/0')];x=out[:,i];d=x-full;lo,hi=np.percentile(d[boot].mean(1),[2.5,97.5]);w.writerow([name,b,q,j,int(x.sum()),x.mean(),(x-base).mean(),d.mean(),lo,hi])
    with open(root/f'paired{name}.csv','w') as fp:
        a=csv.writer(fp);a.writerow(['id',*names]);a.writerows([[i,*row.astype(int)] for i,row in enumerate(hit)])
if __name__=='__main__':
 with open(root/'online.csv','w') as fp:
    w=csv.writer(fp);w.writerow('model beta arm k hits rate gain_vs_none delta_vs_full lo hi'.split())
    for n in ['3072','3073','3074']:check(n,w)
