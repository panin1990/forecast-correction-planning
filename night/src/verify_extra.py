from extra import *
from pathlib import Path

def verify(root):
 prev=None
 for file in sorted(root.glob('s[0-9].npz')):
    z=np.load(file);h=z['hit'];paths=z['paths'];xy=z['xy'];active=~prev if prev is not None else np.ones_like(h,bool);pos=pos if prev is not None else np.broadcast_to(xy[:,0,None],h.shape+(2,)).copy()
    assert np.array_equal(np.isfinite(paths).all((2,3)),active)
    assert np.array_equal(paths[:,:,0][active],pos[active]);pos[active]=paths[:,:,-1][active];assert np.array_equal(pos,z['pos'])
    ds=np.linalg.norm(paths[:,:,1:]-xy[:,None,None,1],axis=3);assert np.array_equal(h,(ds<16).any(2)|~active)
    if root.name=='smooth':assert np.nanmax(abs(np.diff(paths,axis=2)))<=5.0001
    if root.name=='cem4x64':
        i,j=np.where(active);choice=z['choice'][i,j];assert np.array_equal(choice,z['scores'][i,j,:,j].argmin(1));assert np.array_equal(z['executed'][i,j],z['samples'][i,j,choice]);assert z['samples'].shape[2]==256
    if root.name=='ablate':
        base=np.load(runs/'3072'/file.name);ix=[0,12,1,13];print('match',file.name,(z['picks'][:,ix]!=base['picks'][:128]).sum(),(h[:,ix]!=base['hit'][:128]).sum())
    prev=h
 assert prev is not None and int(file.stem[1:])==(9 if root.name=='short' else 5)
 return h
if __name__=='__main__':
 with open(runs/'all.csv','w') as out:
    w=csv.writer(out);w.writerow('directory column tasks hits stages jobs wall_seconds'.split())
    for root in sorted([*runs.iterdir(),*Path('night/cem/out').iterdir()]):
        if not (root/'s0.npz').exists():continue
        h=verify(root);zs=[np.load(file) for file in sorted(root.glob('s[0-9].npz'))];z=zs[-1];names=z['names'] if 'names' in z else list('ABCD')+(['new'+k for k in 'ABCD'] if h.shape[1]>4 else [])
        assert len(names)==h.shape[1]
        for k,n in enumerate(names):w.writerow([root.name,n,len(h),h[:,k].sum(),len(zs),sum(int(q['jobs']) for q in zs),sum(float(q['elapsed']) for q in zs)])
