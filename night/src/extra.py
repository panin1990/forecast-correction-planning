from trial import *

def smooth(e):
    collision=e._apply_collisions
    def bounded(start,end):
        q=collision(start,end)
        return start.clone() if (q-start).abs().max().item()>5.0001 else q
    e._apply_collisions=bounded

def transform(x,t,action=False):
 y=x.copy()
 if t=='swap':return y[...,::-1].copy()
 if t=='flip':y[...,1]=(0 if action else 224)-y[...,1]
 return y

def proposals(t,n,k):
 a=c.actions((126000 if t<6 else 147000)+t,600*64).reshape(600,64,25,2)[:n]
 if k>64:a=np.concatenate([a,c.actions(146000+t,n*(k-64)).reshape(n,k-64,25,2)],1)
 return a[:,:k]

def filedata(file):return {k:torch.tensor(v) for k,v in np.load(file).items()}

def replay(tag,bundle,n,score,names,k=64,kind='',block=25):
 folder=runs/tag;folder.mkdir(exist_ok=True);ref=runs/'3072';xy=transform(np.load(ref/'s0.npz')['xy'][:n],kind);m,mu,std=bundle
 es=[scene(130000+i) for i in range(n)]
 for e,(a,b) in zip(es,xy):
    if kind=='smooth':smooth(e)
    if kind=='swap':e.wall_axis=0
    if kind=='flip':e.door_positions=224-e.door_positions
    e.agent_position=torch.tensor(a);e.target_position=torch.tensor(b)
 g=c.encode(m,[e._render_frame(e.target_position).permute(1,2,0).numpy() for e in es])
 pos=xy[:,0,None,:].repeat(len(names),1);hit=np.zeros(pos.shape[:2],bool)
 for t in range(150//block):
    file=folder/f's{t}.npz'
    if file.exists():
        data=np.load(file);assert list(data['names'])==names;pos=data['pos'];hit=data['hit'];continue
    start=time.monotonic();actions=transform(proposals(t,n,k),kind,True);cache={};prev=None
    if t<6 and not kind:
        old=np.load(ref/f's{t}.npz');ids=old['ids'][:n];prev=torch.tensor(old['p']);starts=old['paths'][:n,:,0]
        for i,j in zip(*np.where(ids>=0)):cache[i,starts[i,j].tobytes()]=ids[i,j]
    batches=defaultdict(list)
    for i,h in zip(*np.where(~hit)):batches[i,pos[i,h].tobytes()].append(h)
    picks=np.full(hit.shape,-1);paths=np.full((*hit.shape,block+1,2),np.nan,'f');reused=0
    for cached in [True,False]:
        items=[(key,hs) for key,hs in batches.items() if (key in cache)==cached]
        for j in range(0,len(items),16):
            jobs=items[j:j+16];inds=[i for (i,_),hs in jobs];frames=[]
            if not cached or k>64:
                for (i,_),hs in jobs:
                    e=es[i];e.agent_position=torch.tensor(pos[i,hs[0]]);frames.append(e.render())
                p=predictions(m,mu,std,frames,actions[inds,64 if cached else 0:])
            if cached:
                q=prev[[cache[key] for key,hs in jobs],:k];reused+=len(jobs);p=q if k<=64 else torch.cat([q,p],1)
            sc=score(p,g[inds]);assert torch.isfinite(sc).all() and sc.shape==(len(jobs),len(names),k);ch=sc.argmin(2).numpy()
            for l,((i,_),hs) in enumerate(jobs):
                begin=pos[i,hs[0]].copy();memo={}
                for h in hs:
                    pick=ch[l,h];picks[i,h]=pick
                    if pick not in memo:
                        es[i].agent_position=torch.tensor(begin);memo[pick]=execute(es[i],actions[i,pick,:block])
                    path,ds=memo[pick];paths[i,h]=path;pos[i,h]=path[-1];hit[i,h]=ds.min()<16
    print(tag,t,len(batches),reused,time.ctime());save(file,xy=xy,paths=paths,picks=picks,hit=hit,pos=pos,names=names,reused=reused,jobs=len(batches),elapsed=time.monotonic()-start)
 return hit

def swaps(f,other):
 ns=[];funcs=[]
 for lab,p,r in [('base',f,f),('R',f,other),('P',other,f),('both',other,other)]:
    ns.extend(lab+k for k in 'ABCD');funcs.append(four(dict(r,P=p['P'])))
 return ns,lambda x,g:torch.cat([fn(x,g) for fn in funcs],1)

def ablations(bundle,f):
 from ablate import build
 names,func=build(f);pols=[a+'_'+b for a in names for b in ('L2','SFA')]
 replay('ablate',bundle,128,func,pols)

def sample(bundle,f):
 folder=runs/'size';folder.mkdir(exist_ok=True);ns=[];weights=[];rows=[]
 for j in range(3):
    file=folder/f'cal{j}.npz'
    if not file.exists():
        x,y,st=calibration(*bundle,180000+j*3000,1024);save(file,x=x,y=y,states=st)
    data=filedata(file)
    for n in (8,16,32,64,128,256,512,1024):
        u,v,w=fit(data['x'][:n],data['y'][:n]);weights.append((u,v,w));ns.extend([f'{j}_{n}_{met}' for met in ['L2','SFA']]);e=(f['x'][512:]-u)@w+v-f['y'][512:];rows.append([j,n,e.square().mean().item(),(e@f['P']).square().sum(1).mean().item()])
 with open(folder/'errors.csv','w') as fp:
    wr=csv.writer(fp);wr.writerow(['repeat','n','mse','weighted']);wr.writerows(rows)
 def score(p,g):
    out=[]
    for u,v,w in weights:
        d=(p-u)@w+v-g[:,None];out.extend([d.square().sum(-1),(d@f['P']).square().sum(-1)])
    return torch.stack(out,1)
 replay('size',bundle,80,score,ns)

@torch.inference_mode()
def main_extra(args):
 bundle=load('3072');f=filedata(runs/'3072/fit.npz')
 for tag in args:
    if tag=='ablate':ablations(bundle,f)
    elif tag=='size':sample(bundle,f)
    elif tag=='swapfit':
        folder=runs/tag;folder.mkdir(exist_ok=True);other=prepare(folder,bundle,160000);names,func=swaps(f,other);replay(tag,bundle,128,func,names)
    elif tag=='distance':
        xy=np.vstack([pairs(141000+j,100,25+25*j,50+25*j) for j in range(9)])
        simulate(runs/tag,bundle,xy,four(f),seed=144000,base=142000,cache=False)
    else:
        assert tag in ['smooth','swap','flip','k32','k128','short'];replay(tag,bundle,120,four(f),list('ABCD'),k={'k32':32,'k128':128}.get(tag,64),kind=tag if tag in ('swap','flip','smooth') else '',block=15 if tag=='short' else 25)
if __name__=='__main__':main_extra(sys.argv[1:])
