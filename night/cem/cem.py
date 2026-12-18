"""Exploratory: CEM-подобный адаптивный поиск 4×64 против фиксированных 256 на SADL 3072. Не официальный CEM, см. README.md."""
from trial import *
out=Path('night/cem/out');ACTIONS=156000;NOISE=157000

def search(gid,own,first,noise,predict,elite):
 # gid: группа (задача, текущее состояние) поиска; own: политика, чьей терминальной оценкой ранжируются элиты.
 # Раунд 0 общий для группы, дальше у поиска свои элиты при общем шуме noise[j]; одинаковые поиски прогнозируются один раз.
 m=len(gid);rounds=noise.shape[1]+1;k=first.shape[1];samples=np.empty((m,rounds*k,25,2),'f');mean=np.empty((m,rounds-1,25,2),'f');std=mean.copy();rows=np.arange(m);rollouts=0
 for q in range(rounds):
    x=first[gid] if q==0 else np.clip(mean[:,q-1,None]+std[:,q-1,None]*noise[:,q-1],-1,1)
    keys={};inv=np.array([keys.setdefault(gid[j].tobytes()+x[j].tobytes(),j) for j in rows]);rep=np.unique(inv)
    sc=np.asarray(predict(gid[rep],x[rep]))[np.searchsorted(rep,inv)];rollouts+=len(rep)*k
    if q==0:scores=np.empty((m,rounds*k,sc.shape[-1]),'f')
    samples[:,q*k:(q+1)*k]=x;scores[:,q*k:(q+1)*k]=sc
    if q<rounds-1:
        top=np.argsort(sc[rows,:,own],1,kind='stable')[:,:elite];e=np.take_along_axis(x,top[:,:,None,None],1);mean[:,q]=e.mean(1);std[:,q]=e.std(1)
 return dict(samples=samples,scores=scores,mean=mean,std=std,choice=scores[rows,:,own].argmin(1),rollouts=rollouts)

def adaptive(folder,bundle,xy,score,policies=4,k=64,rounds=4,elite=8,seed=ACTIONS,noise=NOISE,base=155000,stages=6,chunk=16):
 folder.mkdir(exist_ok=True,parents=True);m,mu,std=bundle;n=len(xy);envs=[scene(base+i) for i in range(n)];K=k*rounds
 for e,(x,g) in zip(envs,xy):e.agent_position=torch.tensor(x);e.target_position=torch.tensor(g)
 g=c.encode(m,[e._render_frame(e.target_position).permute(1,2,0).numpy() for e in envs]);hit=np.zeros((n,policies),bool);pos=xy[:,0,None,:].repeat(policies,1)
 for t in range(stages):
    file=folder/f's{t}.npz'
    if file.exists():
        with np.load(file) as old:
            assert np.array_equal(old['xy'],xy);hit=old['hit'];pos=old['pos']
        continue
    # Первые k из тех же c.actions(seed+t,n*K), что у simulate(k=K,seed=seed): общий старт с фиксированным планировщиком.
    starttime=time.monotonic();first=c.actions(seed+t,n*K).reshape(n,K,25,2)[:,:k];eps=np.random.default_rng(noise+t).standard_normal((n,rounds-1,k,25,2)).astype('f')
    batch=defaultdict(list)
    for i,h in zip(*np.where(~hit)):batch[i,pos[i,h].tobytes()].append(h)
    items=list(batch.items());task=np.array([i for (i,_),_ in items],int);print(folder,t,len(items),time.ctime());frames=[]
    for (i,_),ks in items:
        e=envs[i];e.agent_position=torch.tensor(pos[i,ks[0]]);frames.append(e.render())
    z=c.encode(m,frames) if items else None;gid=np.array([j for j,(_,ks) in enumerate(items) for h in ks],int);own=np.array([h for _,ks in items for h in ks],int);seconds=0
    def predict(groups,acts):
        nonlocal seconds
        tick=time.monotonic();res=[]
        for s0 in range(0,len(groups),chunk):
            q=groups[s0:s0+chunk];a=(torch.tensor(acts[s0:s0+chunk])-mu)/std;sc=score(c.roll(m,z[q].to(c.device),a.to(c.device),1.).cpu(),g[task[q]])
            assert torch.isfinite(sc).all() and sc.shape==(len(q),policies,k);res.append(sc.permute(0,2,1).numpy())
        seconds+=time.monotonic()-tick;return np.concatenate(res)
    keep=dict(choice=np.full(hit.shape,-1,int),ids=np.full(hit.shape,-1,int),executed=np.full((*hit.shape,25,2),np.nan,'f'),paths=np.full((*hit.shape,26,2),np.nan,'f'),samples=np.full((*hit.shape,K,25,2),np.nan,'f'),scores=np.full((*hit.shape,K,policies),np.nan,'f'),mean=np.full((*hit.shape,rounds-1,25,2),np.nan,'f'),std=np.full((*hit.shape,rounds-1,25,2),np.nan,'f'));rollouts=0
    if items:
        r=search(gid,own,first[task],eps[task[gid]],predict,elite);rollouts=r['rollouts'];done={}
        for j,(q,h) in enumerate(zip(gid,own)):
            i=task[q];seq=r['samples'][j,r['choice'][j]];key=(q,seq.tobytes())
            if key not in done:
                e=envs[i];e.agent_position=torch.tensor(pos[i,h]);done[key]=execute(e,seq)
            path,ds=done[key];keep['ids'][i,h]=q;keep['executed'][i,h]=seq;keep['paths'][i,h]=path
            for name in ['choice','samples','scores','mean','std']:keep[name][i,h]=r[name][j]
            hit[i,h]=ds.min()<16;pos[i,h]=path[-1]
    save(file,xy=xy,g=g,hit=hit,pos=pos,**keep,rollouts=rollouts,seconds=seconds,jobs=len(items),elapsed=time.monotonic()-starttime)
 return hit

def table(fixed,cem,file,boot=10000):
 assert not file.exists();a,b=contrast(fixed),contrast(cem);n=len(fixed);idx=np.random.default_rng(129001).integers(n,size=(boot,n));rows=[]
 for planner,vals in [('fixed256',a),('cem4x64',b),('cem-fixed',{k:b[k]-a[k] for k in a})]:
    for metric,x in vals.items():
        lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5]);rows.append(dict(planner=planner,metric=metric,mean=x.mean(),lo=lo,hi=hi,n=n))
 tmp=file.with_suffix('.tmp')
 with open(tmp,'w',newline='') as f:
    w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.rename(file);return rows

@torch.inference_mode()
def main(fit=Path('night/runs/3072/fit.npz'),out=out,n=144):
 assert fit.exists(),'сначала заморозить night/runs/3072/fit.npz'
 with np.load(fit) as raw:f={k:torch.tensor(v) for k,v in raw.items()};known=[raw['states'][:,:4],raw['sstates'][:,:4]]
 xy=pairs(154000,n);states=np.vstack([xy.reshape(-1,4),pairs(121070,600).reshape(-1,4),*known,np.load('final/geometry/far.npz')['xy'].reshape(-1,4)]);assert len(np.unique(states,axis=0))==len(states)
 bundle=load('3072');assert not any(m.training for m in bundle[0].modules());print('3072',time.ctime())
 cem=adaptive(out/'cem4x64',bundle,xy,four(f));fixed=simulate(out/'fixed256',bundle,xy,four(f),k=256,seed=ACTIONS,base=155000,cache=False)
 file=out/'fixed256/executed.npz'
 if not file.exists():
    ex=[]
    for t in range(6):
        picks=np.load(out/f'fixed256/s{t}.npz')['picks'];acts=c.actions(ACTIONS+t,n*256).reshape(n,256,25,2);ex.append(np.where((picks>=0)[...,None,None],acts[np.arange(n)[:,None],picks.clip(0)],np.nan))
    save(file,executed=np.stack(ex,1).astype('f'))
 for name,hit in [('cem4x64',cem),('fixed256',fixed)]:
    st=[np.load(out/name/f's{t}.npz') for t in range(6)];print(name,'hits ABCD',hit.sum(0),'predict s %.1f wall s %.1f'%(sum(float(s['seconds']) for s in st),sum(float(s['elapsed']) for s in st)),'rollouts',sum(int(s['rollouts']) for s in st) if 'rollouts' in st[0] else '')
 file=out/'table.csv'
 if file.exists():print('table exists, not overwritten',file)
 else:
    for r in table(fixed,cem,file):print(*r.values())
if __name__=='__main__':main()
