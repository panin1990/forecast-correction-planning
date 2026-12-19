import sys
sys.path.insert(0,'night/transfer')
from maps import *
import trial as tr,time
spaces=[np.linalg.qr(np.random.default_rng(610000+i).normal(size=(192,4)))[0] for i in range(20)]

def policies(h):
 maps='OUL' if h=='O' else 'O'+h
 names=['A']+[c+j for c in 'BC' for j in maps]+['D'+r+p for r in maps for p in maps if 'O' in (r,p) or r==p]
 if h=='O':names+=['top4','rest4','top8','top16']+['rand'+str(i) for i in range(20)]
 return names

def evaluate(a,g,f,names):
 d=a-g[:,None];q={i:(a-z['u'])@z['w']+z['v']-g[:,None] for i,z in f.items()};sc={'A':(d*d).sum(-1)}
 for i,z in f.items():
    sc['B'+i]=(q[i]**2).sum(-1);sc['C'+i]=((d@z['P'])**2).sum(-1)
    for j,b in q.items():
        if 'D'+j+i in names:sc['D'+j+i]=((b@z['P'])**2).sum(-1)
 if 'top4' in names:
    z=f['O'];x=d@z['V'];y=q['O']@z['V'];w=(z['lam'][0]/z['lam'])**2
    for k in (4,8,16):sc['top'+str(k)]=(y[...,:k]**2)@w[:k]+(x[...,k:]**2)@w[k:]
    sc['rest4']=(x[...,:4]**2)@w[:4]+(y[...,4:]**2)@w[4:]
    for i,Q in enumerate(spaces):sc['rand'+str(i)]=((x+((y-x)@Q)@Q.T)**2)@w
 return np.stack([sc[k] for k in names],1)

def prepare(name,h,bundle):
 path=cache/f'{name}{h}_fit.npz'
 if not path.exists():
    tr.scene=lambda i:world(h,i);s=seed(h);x,y,states=tr.calibration(*bundle,s+2000,512);u,v,w=tr.fit(x,y);b=tr.basis(bundle[0],s+4000)
    tr.save(path,x=x,y=y,u=u,v=v,w=w,states=states,**b)
 z=np.load(path);return {k:z[k].astype(float) for k in ('u','v','w','P','lam','V')}

def render(e,x):return e._render_frame(torch.tensor(x)).permute(1,2,0).numpy()

def dynamics(h,start,goal,act):
 x=start[:,None];ds=[]
 for a in act.transpose(2,0,1,3):
    x=step(h,x,a);ds.append(np.linalg.norm(x-goal[:,None],axis=2))
 return x,np.minimum.reduce(ds)

@torch.inference_mode()
def run(name,h):
 torch.set_num_threads(1);bundle=tr.load(name);m,mu,std=bundle
 if h.startswith('fit'):
    prepare(name,h[-1],bundle);return
 f={j:prepare(name,j,bundle) for j in ('OUL' if h=='O' else 'O'+h)};xy=tasks(h);n=len(xy);names=policies(h);s=seed(h)
 e=world(h,s+1000);g=np.concatenate([tr.c.encode(m,[render(e,x) for x in xy[i:i+32,1]]).numpy() for i in range(0,n,32)]).astype(float)
 pos=np.repeat(xy[:,0,None],len(names),axis=1);hit=np.zeros(pos.shape[:2],bool)
 for t in range(6):
    file=cache/f'{name}{h}_{t}.npz'
    if file.exists():
        z=np.load(file);assert list(z['names'])==names and np.array_equal(z['xy'],xy);pos=z['pos'];hit=z['hit'];continue
    a=tr.c.actions(s+100+t,n*64).reshape(n,64,25,2);batch=tr.defaultdict(list);picks=np.full(hit.shape,-1);start=pos.copy();covered=np.zeros_like(hit);best=np.full(hit.shape,np.nan,'f');pred=[]
    for i,j in zip(*np.where(~hit)):batch[i,pos[i,j].tobytes()].append(j)
    items=list(batch.items());print(name,h,t,len(items),time.ctime());tick=time.monotonic()
    for off in range(0,len(items),16):
        jobs=items[off:off+16];ii=[key[0] for key,_ in jobs];x=np.array([start[i,hs[0]] for (i,_),hs in jobs]);p=tr.predictions(m,mu,std,[render(e,u) for u in x],a[ii]).numpy()
        if not t:pred.append(p)
        sc=evaluate(p.astype(float),g[ii],f,names);assert np.isfinite(sc).all();ch=sc.argmin(2);end,d=dynamics(h,x,xy[ii,1],a[ii]);assert free(h,end).all()
        for j,((i,_),hs) in enumerate(jobs):
            sel=ch[j,hs];picks[i,hs]=sel;covered[i,hs]=d[j].min()<16;best[i,hs]=d[j].min();hit[i,hs]=d[j,sel]<16;pos[i,hs]=end[j,sel]
    tr.save(file,names=names,start=start,pos=pos,hit=hit,picks=picks,covered=covered,best=best,xy=xy,g=g,p=np.concatenate(pred) if pred else [],elapsed=time.monotonic()-tick)
if __name__=='__main__':run(*sys.argv[1:])
