from geometry import geo,free,upstream,scene,c,s,execute
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, model, time, sys, csv
runs=Path('night/runs')

def pairs(seed,n,low=175,high=250):
 rng=np.random.default_rng(seed);tasks=[]
 while len(tasks)<n:
    start=rng.uniform(21,203,2).astype('f')
    if not free(start):continue
    for _ in range(200):
        g=rng.uniform(21,203,(256,2)).astype('f');g=g[free(g)];d=geo(np.broadcast_to(start,g.shape).astype(float),g.astype(float));ok=np.flatnonzero((d>=low)&(d<high))
        if len(ok):tasks.append([start,g[ok[0]]]);break
    else:print('redraw',start)
 return np.array(tasks)

def fit(x,y):
 u=x.mean(0);v=y.mean(0);g=(x-u).double()
 return u,v,torch.linalg.solve(g.T@g+.01*torch.eye(g.size(1)),g.T@(y-v).double()).float()

def contrast(x):
 a,b,c0,d=x.astype(float).T
 return {**dict(zip('ABCD',[a,b,c0,d])),'B-A':b-a,'C-A':c0-a,'D-C':d-c0,'D-A':d-a,'D-B':d-b,'interaction':(d-c0)-(b-a)}

def save(file,**kw):
 assert not file.exists();tmp=file.with_suffix('.tmp.npz');np.savez(tmp,**kw);tmp.rename(file)

def load(name):
 if name=='lewm':return model.load(device=c.device),0.,float(c.actions(101000,640)[:512].std())
 path=s.HERE if name=='3072' else Path('night/models/raw')/name
 return s.load(path,device=c.device),*s.action_stats(path)

def predictions(m,mu,std,frames,a):
 z=c.encode(m,frames);act=(torch.tensor(a)-mu)/std
 return torch.cat([c.roll(m,h.to(c.device),b.to(c.device),1.).cpu() for h,b in zip(z.split(4),act.split(4))])

def calibration(m,mu,std,seed=100000,n=640):
 a=c.actions(seed+1000,n);p=[];y=[];states=[]
 for j in range(0,n,32):
    es=[scene(seed+i) for i in range(j,min(j+32,n))];states.extend(e._get_obs().numpy() for e in es)
    p.append(predictions(m,mu,std,[e.render() for e in es],a[j:j+32,None])[:,0]);
    for e,seq in zip(es,a[j:j+32]):execute(e,seq)
    y.append(c.encode(m,[e.render() for e in es]))
 return torch.cat(p),torch.cat(y),np.array(states)

def basis(m,seed=110000):
 actions=c.actions(seed+1000,4000).reshape(1000,100,2);zs=[];frames=[];states=[]
 for j in range(1000):
    e=scene(seed+j);states.append(e._get_obs().numpy())
    for t in range(20):
        frames.append(e.render())
        for a in actions[j,t*5:t*5+5]:e.step(a)
    if len(frames)>=160:zs.append(c.encode(m,frames));frames=[]
 z=torch.cat(zs);B=upstream()['SlowBasis'](z,np.repeat(np.arange(1000),20),np.tile(np.arange(20)*5,1000),5);assert B.n_pairs==19000
 return dict(P=B.projector(2),V=B.V,lam=B.lam,Z=z,sstates=states)

def prepare(folder,bundle,seed=100000):
 file=folder/'fit.npz'
 if not file.exists():
    x,y,states=calibration(*bundle,seed);u,v,w=fit(x[:512],y[:512]);assert torch.equal((x-u)@w+v,c.correctors(x[:512],y[:512])['ridge'](x));print('calibrated',time.ctime());save(file,x=x,y=y,states=states,u=u,v=v,w=w,**basis(bundle[0],seed+10000))
 return {k:torch.tensor(v) for k,v in np.load(file).items()}

def four(f):
 def scores(p,g):
    d=p-g[:,None];e=(p-f['u'])@f['w']+f['v']-g[:,None]
    return torch.stack([h.square().sum(-1) for h in [d,e,d@f['P'],e@f['P']]],1)
 return scores

def simulate(folder,bundle,xy,score,policies=4,k=64,seed=126000,base=130000,stages=6,cache=True):
 folder.mkdir(exist_ok=True,parents=True);m,mu,std=bundle;n=len(xy);envs=[scene(base+i) for i in range(n)]
 for e,(x,g) in zip(envs,xy):e.agent_position=torch.tensor(x);e.target_position=torch.tensor(g)
 g=c.encode(m,[e._render_frame(e.target_position).permute(1,2,0).numpy() for e in envs]);hit=np.zeros((n,policies),bool);pos=xy[:,0,None,:].repeat(policies,1)
 for t in range(stages):
    file=folder/f's{t}.npz'
    if file.exists():
        with np.load(file) as old:
            assert np.array_equal(old['xy'],xy);hit=old['hit'];pos=old['pos']
        continue
    starttime=time.monotonic();actions=c.actions(seed+t,n*k).reshape(n,k,25,2);batch=defaultdict(list);seconds=0
    for i,h in zip(*np.where(~hit)):batch[i,pos[i,h].tobytes()].append(h)
    items=list(batch.items());print(folder,t,len(items),time.ctime());picks=np.full(hit.shape,-1,int);paths=np.full((*hit.shape,26,2),np.nan,'f');records=[];probs=[];ids=np.full(hit.shape,-1,int)
    for offset in range(0,len(items),16):
        jobs=items[offset:offset+16];inds=[i for (i,_),ks in jobs];frames=[]
        for (i,_),ks in jobs:
            e=envs[i];e.agent_position=torch.tensor(pos[i,ks[0]]);frames.append(e.render())
        tick=time.monotonic();p=predictions(m,mu,std,frames,actions[inds]);sc=score(p,g[inds]);assert torch.isfinite(sc).all() and sc.shape==(len(jobs),policies,k);choices=sc.argmin(-1).numpy();seconds+=time.monotonic()-tick
        if cache or not t:records.append(p.numpy());probs.append(sc.numpy())
        for j,((i,_),ks) in enumerate(jobs):
            e=envs[i];start=pos[i,ks[0]].copy();done={}
            for h in ks:
                pick=choices[j,h];ids[i,h]=offset+j;picks[i,h]=pick
                if pick not in done:
                    e.agent_position=torch.tensor(start);done[pick]=execute(e,actions[i,pick])
                path,ds=done[pick];paths[i,h]=path;hit[i,h]=ds.min()<16;pos[i,h]=path[-1]
    save(file,xy=xy,g=g,hit=hit,pos=pos,picks=picks,ids=ids,paths=paths,p=np.concatenate(records) if records else [],scores=np.concatenate(probs) if probs else [],seconds=seconds,jobs=len(items),elapsed=time.monotonic()-starttime)
 return hit

@torch.inference_mode()
def main(names):
 xy=pairs(121070,600)
 for name in names:
    folder=runs/name;folder.mkdir(exist_ok=True);bundle=load(name);assert not any(m.training for m in bundle[0].modules());print(name,time.ctime());f=prepare(folder,bundle)
    states=np.vstack([xy.reshape(-1,4),f['states'][:,:4],f['sstates'][:,:4],np.load('final/geometry/far.npz')['xy'].reshape(-1,4)]);assert len(np.unique(states,axis=0))==len(states)
    simulate(folder,bundle,xy,four(f))
if __name__=='__main__':main(sys.argv[1:])
