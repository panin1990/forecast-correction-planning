import numpy as np,torch,time
from pathlib import Path
from navigate import c,scene
import sadl_model as s
root=Path('final');u,v,W=[torch.from_numpy(np.load(root/(k+'.npy'))) for k in ['u','v','W']]
def R(p):return (p-u)@W+v
@torch.inference_mode()
def roll(m,z,a):
 b,k=a.shape[:2];x=a.reshape(b*k,5,10);h=z.repeat_interleave(k,0)[:,None];out=[]
 for j in range(5):
    q=m.predict(h,x[:,max(j-2,0):j+1])[:,-1:];out.append(q);h=torch.cat([h[:,-2:],q],1)
 return torch.cat(out,1).reshape(b,k,5,192)
def scores(p,g):
 a,b=[(t-g[:,None,None]).square().sum(-1) for t in (p,R(p))];return torch.stack([a[:,:,-1],b[:,:,-1],a.amin(2),b.amin(2)],1)
def execute(e,seq):
 xy=[e.agent_position.numpy().copy()];ds=[]
 for a in seq:
    _,_,_,_,info=e.step(a);ds.append(info['distance_to_target']);xy.append(e.agent_position.numpy().copy())
 return np.array(xy),np.array(ds)
@torch.inference_mode()
def plan(m,name,base,n,seed):
 folder=root/name;folder.mkdir(exist_ok=True);mu,std=s.action_stats();acts=np.stack([c.actions(seed+j,n*64).reshape(n,64,25,2) for j in range(2)]);np.save(folder/'actions.npy',acts)
 links=np.full((n,4),-1);ends=np.zeros((n,4));idx=np.full((n,4,2),-1);history=np.zeros((n,4,26,2),'f');queue=[(i,scene(base+i)) for i in range(n)]
 for stage in range(2):
    nextq=[];dct={};records=[]
    for start in range(0,len(queue),16):
        tasks,envs=zip(*queue[start:start+16]);z=c.encode(m,[e.render() for e in envs]);g=c.encode(m,[e._target_img.permute(1,2,0).numpy() for e in envs]);a=(torch.tensor(acts[stage,list(tasks)])-mu)/std
        p=torch.cat([roll(m,h.to(c.device),b.to(c.device)).cpu() for h,b in zip(z.split(4),a.split(4))]);sc=scores(p,g);picks=sc.argmin(-1).numpy()
        for j,(i,e) in enumerate(zip(tasks,envs)):
            row=start+j;pos=e.agent_position.clone();records.append((i,pos.numpy(),e.target_position.numpy(),z[j].numpy(),g[j].numpy(),p[j].numpy(),sc[j].numpy(),picks[j]))
            for k,pick in enumerate(picks[j]):
                if stage and links[i,k]!=row:continue
                idx[i,k,stage]=pick;e.agent_position=pos.clone();xy,ds=execute(e,acts[stage,i,pick]);hits=np.flatnonzero(ds<16);ends[i,k]=ds[hits[0]] if len(hits) else ds[-1]
                if not stage:
                    history[i,k]=xy
                    if not len(hits):
                        key=(i,xy[-1].tobytes())
                        if key not in dct:
                            b=scene(base+i);b.agent_position=e.agent_position.clone();dct[key]=len(nextq);nextq.append((i,b))
                        links[i,k]=dct[key]
    print(name,stage,len(records));np.savez(folder/f'plan{stage}',**dict(zip('task pos goal z g p score pick'.split(),map(np.stack,zip(*records)))));queue=nextq
 hit=ends<16;print(name,hit.sum(0),((~hit[:,0])&hit[:,1]).sum(),(hit[:,0]&~hit[:,1]).sum());np.savez(folder/'episodes',idx=idx,links=links,ends=ends,history=history,hit=hit)
 if name=='old':
    old=np.load('sadl.npz')
    for k,key in enumerate(('raw','ridge')):
        mask=idx[:,k]>=0;assert np.array_equal(idx[:,k][mask],old[key+'idx'].T[mask]);assert np.array_equal(ends[:,k],old[key])
    print('exact old replay')
if __name__=='__main__':
 states=[scene(i)._get_obs().numpy().tobytes() for i in [*range(22000,22640),*range(32000,32128),*range(42000,42512)]];assert len(states)==len(set(states));m=s.load(device=c.device);plan(m,'old',32000,128,91000);plan(m,'fresh',42000,512,92000)
