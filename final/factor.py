from geometry import *
from types import SimpleNamespace
from collections import defaultdict

def pairs(b):
 rng=np.random.default_rng(61070+b);low,high=[(25,75),(175,250)][b];tasks=[]
 while len(tasks)<600:
    start=rng.uniform(21,203,2).astype('f')
    if not free(start):continue
    for _ in range(200):
        g=rng.uniform(21,203,(256,2)).astype('f');g=g[free(g)];d=geo(np.broadcast_to(start,g.shape).astype(float),g.astype(float));ok=np.flatnonzero((d>=low)&(d<high))
        if len(ok):tasks.append([start,g[ok[0]]]);break
    else:print('no eligible goal in 51200 proposals; redraw start',start)
 return np.array(tasks)

def summary(tag,Y):
 idx=np.random.default_rng(81028).integers(600,size=(5000,600));a,b,c0,d=Y.T;vals={**dict(zip('ABCD',Y.T)),'B-A':b-a,'D-C':d-c0,'C-A':c0-a,'D-B':d-b,'interaction':(d-c0)-(b-a)}
 with open(out/(tag+'.csv'),'w') as f:
    w=csv.writer(f);w.writerow(['metric','mean','lo','hi']);
    for k,x in vals.items():
        row=[k,x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])];w.writerow(row);print(tag,*row)
@torch.inference_mode()
def run(m,P,b,xy):
 tag=['near','far'][b];steps=[2,6][b];mu,std=s.action_stats();impl=upstream()['install_sfa_cost'](SimpleNamespace(),P);n=len(xy);envs=[scene(60000+b*600+i) for i in range(n)]
 for e,(start,goal) in zip(envs,xy):e.agent_position=torch.tensor(start);e.target_position=torch.tensor(goal)
 g=c.encode(m,[e._render_frame(e.target_position).permute(1,2,0).numpy() for e in envs]);actions=np.stack([c.actions(96000+10*b+t,n*64).reshape(n,64,25,2) for t in range(steps)]);np.save(out/(tag+'_actions.npy'),actions)
 hit=np.zeros((n,4),bool);pos=xy[:,0,None,:].repeat(4,1);first=np.empty((n,4));rows=[];paths=[]
 for t in range(steps):
    batch=defaultdict(list)
    for i,k in zip(*np.where(~hit)):batch[i,pos[i,k].tobytes()].append(k)
    print(tag,t,len(batch));items=list(batch.items())
    for offset in range(0,len(items),16):
        jobs=items[offset:offset+16];inds=[i for (i,_),ks in jobs];frames=[]
        for (i,_),ks in jobs:
            e=envs[i];e.agent_position=torch.tensor(pos[i,ks[0]]);frames.append(e.render())
        z=c.encode(m,frames);a=(torch.tensor(actions[t,inds])-mu)/std;p=torch.cat([roll(m,h.to(c.device),u0.to(c.device))[:,:,-1].cpu() for h,u0 in zip(z.split(4),a.split(4))]);goal=g[inds];Q=R(p)
        def cost(x):return impl.criterion({'predicted_emb':x[:,:,None,:],'goal_emb':goal})
        sc=torch.stack([(p-goal[:,None]).square().sum(-1),(Q-goal[:,None]).square().sum(-1),cost(p),cost(Q)],1);assert torch.isfinite(sc).all();choices=sc.argmin(-1).numpy()
        for j,((i,_),ks) in enumerate(jobs):
            start=pos[i,ks[0]].copy();rows.append((i,t,start,sc[j].numpy(),choices[j],sum(1<<k for k in ks)))
            for k in ks:
                e=envs[i];e.agent_position=torch.tensor(start);path,ds=execute(e,actions[t,i,choices[j,k]]);paths.append((i,k,t,path,ds));hit[i,k]=ds.min()<16;pos[i,k]=path[-1]
                if t==0:first[i,k]=ds.min()
 np.savez(out/(tag+'.npz'),xy=xy,hit=hit,first=first,**dict(zip('task stage start scores picks mask'.split(),map(np.stack,zip(*rows)))),**dict(zip('i k t path distances'.split(),map(np.stack,zip(*paths)))))
 print(tag,hit.sum(0));summary(tag,hit.astype(float));summary(tag+'_px',first)
if __name__=='__main__':
 torch.set_num_threads(2);basis=np.load(out/'basis.npz');P=torch.tensor(basis['P']);m=s.load(device=c.device);sets=[pairs(b) for b in range(2)];allxy=np.vstack([*sets,basis['states'][:,:4].reshape(-1,2,2),np.stack([scene(i)._get_obs()[:4].numpy().reshape(2,2) for i in [*range(22000,22640),*range(32000,32128),*range(42000,42512)]])]);assert len(np.unique(allxy.reshape(-1,4),axis=0))==len(allxy)
 for b,xy in enumerate(sets):run(m,P,b,xy)
