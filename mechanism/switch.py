"""Study 2 matched replay. Switch after first crossing (decision boundary)."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from trial import c, four, load, predictions, runs, scene
from maps import step
out=Path('mechanism')
@torch.inference_mode()
def run(name):
    torch.set_num_threads(1)
    m,mu,std=load(name); folder=runs/name
    z=np.load(folder/'s0.npz'); xy=z['xy']; g=torch.tensor(z['g']); n=len(xy)
    def read(path):
        f=np.load(path);return {k:torch.tensor(f[k]) for k in ['u','v','w','P'] if k in f}
    f=read(folder/'fit.npz'); fits=[f,dict(read(runs/('new'+name)/'fit.npz'),P=f['P']),dict(read(Path('night/transfer/cache')/(name+'O_fit.npz')),P=f['P'])]
    # A,B,C,D, then hybrids: first letter before crossing, second after; alt corrections hold P fixed.
    labels=['AA','BB','CC','DD','AD','DA','CD','DC','B1','D1','B2','D2']
    pos=np.repeat(xy[:,0,None],len(labels),1); hit=np.zeros(pos.shape[:2],bool); crossed=hit.copy(); env=scene(130000)
    for t in range(6):
        orig=np.load(folder/f's{t}.npz'); acts=c.actions(126000+t,n*64).reshape(n,64,25,2)
        known={}; stored=orig['scores']; paths=orig['paths']; ids=orig['ids']
        for i,j in zip(*np.where(ids>=0)): known[i,paths[i,j,0].tobytes()]=ids[i,j]
        batch=defaultdict(list)
        for i,j in zip(*np.where(~hit)):batch[i,pos[i,j].tobytes()].append(j)
        items=list(batch.items()); picks=np.full(hit.shape,-1); missing=0
        for off in range(0,len(items),16):
            jobs=items[off:off+16]; ii=np.array([key[0] for key,_ in jobs]); x=np.array([pos[key[0],js[0]] for key,js in jobs]); sc=np.zeros((len(jobs),8,64)); todo=[]
            for l,(key,js) in enumerate(jobs):
                if key in known:sc[l,:4]=stored[known[key]]
                if key not in known or max(js)>=8:todo.append(l)
            if todo:
                missing+=len(todo);frames=[env._render_frame(torch.tensor(x[l])).permute(1,2,0).numpy() for l in todo]
                p=predictions(m,mu,std,frames,acts[ii[todo]])
                for r,fitdata in enumerate(fits):
                    scores=four(fitdata)(p,g[ii[todo]]).numpy();assert np.isfinite(scores).all()
                    if r:sc[todo,2+2*r:4+2*r]=scores[:,[1,3]]
                    else:
                        for k,l in enumerate(todo):
                            if jobs[l][0] not in known:sc[l,:4]=scores[k]
            for l,((i,_),js) in enumerate(jobs):
                for j in js:
                    arm='ABCD'.index(labels[j][int(crossed[i,j])]) if j<8 else j-4
                    picks[i,j]=sc[l,arm].argmin()
        i,j=np.where(~hit); a=acts[i,picks[i,j]]
        for delta in a.transpose(1,0,2):
            pos[i,j]=step('O',pos[i,j],delta)
            crossed[i,j]|=(~hit[i,j])&((pos[i,j,0]<112)!=(xy[i,0,0]<112))
            hit[i,j]|=np.linalg.norm(pos[i,j]-xy[i,1],axis=1)<16
        assert np.array_equal(picks[:,:4],orig['picks']) and np.array_equal(pos[:,:4],orig['pos']) and np.array_equal(hit[:,:4],orig['hit'])
        print(name,t,missing,hit.sum(0),flush=True)
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    with open(out/f'switch{name}.csv','w') as fp:
        w=csv.writer(fp, lineterminator='\n');w.writerow(labels);w.writerows(hit.astype(int))
if __name__=='__main__':run(sys.argv[1])
