"""Check fresh runs by replaying selected paths with the reference simulator."""
from pathlib import Path
import sys

import numpy as np
import torch

from trial import c, execute, runs, scene
from maps import measure
out=Path('mechanism')
def check(name):
    rows=np.genfromtxt(out/f'fresh{name}.csv',names=True,delimiter=',');labels=list(rows.dtype.names)
    hit=np.zeros((600,len(labels)),bool);seen=hit.copy();env=scene(194800);base=np.load(runs/name/'s0.npz')
    for t in range(6):
        z=np.load(out/f'fresh{name}_{t}.npz');xy=z['xy'];assert labels==list(z['labels']);arms=z['picks'];allchoice=z['allchoice']
        if not t:
            start=np.repeat(xy[:,0,None],len(labels),axis=1);d=measure('O',xy[:,0],xy[:,1])[0];assert d.min()>=175 and d.max()<250
            assert np.all(allchoice==allchoice[:,:1]);assert len(np.unique(np.vstack([xy.reshape(600,4),base['xy'].reshape(600,4),np.load(runs/name/'fit.npz')['states'][:512,:4]]),axis=0))==1712
        assert np.array_equal(start,z['start']);assert np.array_equal(arms<0,hit)
        a=c.actions(841100+t,600*64).reshape(600,64,25,2)
        for i,j in zip(*np.where(~hit)):
            policy=labels[j][-1 if seen[i,j] else 0];assert arms[i,j]==allchoice[i,j,'ABCDEFGH'.index(policy)]
            env.agent_position=torch.tensor(start[i,j]);env.target_position=torch.tensor(xy[i,1]);path,ds=execute(env,a[i,arms[i,j]])
            hit[i,j]=ds.min()<16;last=np.where(ds<16)[0][0]+1 if hit[i,j] else 25
            seen[i,j]|=np.any((path[1:last+1,0]<112)!=(xy[i,0,0]<112));start[i,j]=path[-1]
        assert np.array_equal(start,z['pos']);assert np.array_equal(hit,z['hit']);assert np.array_equal(seen,z['crossed'])
    assert np.array_equal(hit,np.column_stack([rows[k] for k in labels]));print(name,hit.sum(0),seen.sum(0))
if __name__=='__main__':check(sys.argv[1])
