from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from trial import c, load, predictions, runs, save, scene
import maps
from run_transfer import render
out=Path('mechanism');labels=['A','B','C','D','CD','DC','E','F']
def scores(p,g,f):
    d=p-g[:,None]; q=(p-f['u'])@f['w']+f['v']-g[:,None]; shift=(q-d).mean(1,keepdim=True)
    v=d+shift; w=q-shift
    assert torch.allclose(v+w-d,q,atol=1e-5) and torch.allclose(w.mean(1),d.mean(1),atol=1e-5)
    return torch.stack([h.square().sum(-1) for h in [d,q]+[h@f['P'] for h in (d,q,v,w)]],1)
@torch.inference_mode()
def run(name):
    torch.set_num_threads(1);m,mu,std=load(name);folder=runs/name
    f={k:torch.tensor(v) for k,v in np.load(folder/'fit.npz').items() if k in ['u','w','v','P']}
    maps.seed=lambda h:841000;xy=maps.tasks('O');n=len(xy);e=scene(842000)
    for other in (np.load(folder/'s0.npz')['xy'],np.load(maps.cache/'3073O_0.npz')['xy']):assert len(np.unique(np.vstack([xy,other]).reshape(-1,4),axis=0))==1200
    g=torch.cat([c.encode(m,[render(e,x) for x in xy[i:i+32,1]]) for i in range(0,n,32)])
    pos=np.repeat(xy[:,0,None],len(labels),1); hit=np.zeros(pos.shape[:2],bool);crossed=hit.copy()
    for t in range(6):
        path=out/f'fresh{name}_{t}.npz'
        if path.exists():
            old=np.load(path);assert np.array_equal(xy,old['xy']) and labels==list(old['labels']);pos,hit,crossed=[old[k] for k in ['pos','hit','crossed']];continue
        acts=c.actions(841100+t,n*64).reshape(n,64,25,2);batch=defaultdict(list)
        for i,j in zip(*np.where(~hit)):batch[i,pos[i,j].tobytes()].append(j)
        items=list(batch.items());picks=np.full(hit.shape,-1);start=pos.copy();allchoice=np.full((*hit.shape,len(set(''.join(labels)))),-1)
        for off in range(0,len(items),16):
            jobs=items[off:off+16]; ii=[key[0] for key,_ in jobs]; frames=[render(e,pos[key[0],js[0]]) for key,js in jobs]
            p=predictions(m,mu,std,frames,acts[ii]);sc=scores(p,g[ii],f);assert torch.isfinite(sc).all()
            ch=sc.argmin(2).numpy()
            for l,((i,_),js) in enumerate(jobs):
                for j in js:
                    arm=labels[j][int(crossed[i,j])] if len(labels[j])==2 else labels[j];picks[i,j]=ch[l,'ABCDEFGH'.index(arm)];allchoice[i,j]=ch[l]
        i,j=np.where(~hit);a=acts[i,picks[i,j]]
        for delta in a.transpose(1,0,2):
            pos[i,j]=maps.step('O',pos[i,j],delta);crossed[i,j]|=(~hit[i,j])&((pos[i,j,0]<112)!=(xy[i,0,0]<112));hit[i,j]|=np.linalg.norm(pos[i,j]-xy[i,1],axis=1)<16
        save(path,labels=labels,xy=xy,start=start,pos=pos,hit=hit,crossed=crossed,picks=picks,allchoice=allchoice)
        print(name,t,len(items),hit.sum(0),flush=True)
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    with open(out/f'fresh{name}.csv','w') as fp:
        w=csv.writer(fp, lineterminator='\n');w.writerow(labels);w.writerows(hit.astype(int))
if __name__=='__main__':run(sys.argv[1])
