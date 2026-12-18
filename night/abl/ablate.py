import numpy as np,torch,csv,json,time
from collections import namedtuple
from pathlib import Path
from scipy.stats import rankdata
DIMS=(4,8,16,32,64)
Map=namedtuple('Map','M b H G')
def maps(f):
 x,y=[f[k][:512].double() for k in ('x','y')];u,v,w,V=[f[k].double() for k in ('u','v','w','V')];I=torch.eye(len(u),dtype=torch.double);Z=I*0;a=x-u;b=y-v;out={}
 def add(name,M,offset=None,H=Z,G=I):out[name]=Map(M,v-u@M if offset is None else offset,H,G)
 add('identity',I,u*0);add('mean',I);add('scalar',I*((a*b).sum()/(a.square().sum()+.01)));add('diag',torch.diag((a*b).sum(0)/(a.square().sum(0)+.01)))
 U,_,T=torch.linalg.svd(a.T@b);add('procrustes',U@T);add('linear',torch.linalg.solve(x.T@x+.01*I,x.T@y),0*u);add('affine',w)
 perm=np.random.default_rng(191000).permutation(512);a=x-x.mean(0);add('shuffle',torch.linalg.solve(a.T@a+.01*I,a.T@(y[perm]-y.mean(0))))
 A=torch.linalg.inv(V);Q={k:torch.linalg.qr(torch.randn(len(u),k,generator=torch.Generator().manual_seed(192000+k),dtype=torch.double))[0] for k in DIMS}
 for prefix in ('slow','rest','rand'):
    for k in DIMS:
        L=V[:,:k]@A[:k];L={'slow':L,'rest':I-L,'rand':V@Q[k]@Q[k].T@A}[prefix];add(prefix+str(k),I+(w-I)@L,(v-u@w)@L)
 cond=float(torch.linalg.cond(w));inv=torch.linalg.inv(w) if cond<1e6 else torch.linalg.pinv(w)
 add('both',w,0*u,G=w);add('goal',I,v@inv-u,G=inv);add('setmean',I,v-u@w,w-I);add('contrast',w,0*u,I-w)
 return list(out),list(out.values()),dict(rand=Q,perm=perm,cond=cond,goal='inv' if cond<1e6 else 'pinv')

def scorer(ms,P,dtype=torch.float32):
 pp=P.to(dtype);ms=[Map(*(a.to(dtype) for a in m)) for m in ms]
 def score(p,g):
    p=p.to(dtype);g=g.to(dtype);avg=p.mean(1);out=[]
    for M,b,H,G in ms:
        e=p@M+(avg@H+b-g@G)[:,None];out.extend([e.square().sum(-1),(e@pp).square().sum(-1)])
    return torch.stack(out,1)
 return score
def build(f):
 ns,ms,_=maps(f);return ns,scorer(ms,f['P'])
def holdout(f,ns,ms):
 sc=scorer(ms,f['P'],torch.double)(f['x'][512:,None],f['y'][512:]);return dict(zip(ns,sc.mean(0).reshape(-1,2).tolist()))
def quadratic(ms,P,p,g):
 p=p.double();g=g.double();out=[]
 for M,b,H,G in ms:
    t=p.mean(1)@H+b-g@G
    for B in (torch.eye(len(b),dtype=torch.double),P.double()):
        F=M@B;r=t@B;out.append(((p@(F@F.T))*p).sum(-1)+2*(p*(r@F.T)[:,None]).sum(-1)+r.square().sum(-1)[:,None])
 return torch.stack(out,1)
def selection(score,dist,geod):
 k=score.argmin(1);i=np.arange(len(k));d=dict(pick=k,hit=dist[i,k]<16,tied=(score==score.min(1,keepdims=True)).sum(1)>1)
 for lab,a in [('dist',dist),('geod',geod)]:
    m=np.nanmin(a,1);r=a[i,k]-m;d['regret_'+lab]=r;d['nregret_'+lab]=r/np.maximum(np.nanmax(a,1)-m,1e-10);d['rank_'+lab]=rankdata(a,axis=1,nan_policy='omit')[i,k]
 return d
def diagnose(folder,first,out,repeats=3):
 assert not (out/'table.csv').exists();out.mkdir(exist_ok=True);f={k:torch.tensor(v) for k,v in np.load(folder/'fit.npz').items()};ns,ms,info=maps(f);z=np.load(folder/'s0.npz');a=np.load(first);assert np.array_equal(z['xy'],a['xy']);ix=z['ids'][:,0];p=torch.tensor(z['p'][ix]);g=torch.tensor(z['g']);P=f['P'];err=holdout(f,ns,ms);rows=[];checks={'cond':info['cond'],'goal':info['goal']}
 from trial import four
 def check(key,x,y):checks[key]={'argmin_mismatch':int((x.argmin(2)!=y.argmin(2)).sum()),'max_rel':float(((x-y).abs()/(1+y.abs())).max())}
 sc=scorer(ms,P)(p,g);ref=four(f)(p,g);check('cache',ref,torch.tensor(z['scores'][ix]));check('four',sc[:,[0,12,1,13]],ref)
 q=quadratic(ms,P,p,g);check('quadratic',scorer(ms,P,torch.double)(p,g),q);check('float32',sc,q)
 for i,n in enumerate(ns):
    fn=scorer([ms[i]],P);times=[]
    for _ in range(repeats):
        t=time.monotonic();fn(p,g);times.append((time.monotonic()-t)*1000/len(g))
    for j,metric in enumerate(['L2','SFA']):
        d=selection(sc[:,2*i+j].numpy(),a['dist'],a['geod']);rows.append(dict(policy=n+'_'+metric,residual=err[n][j],ms_pair=np.median(times),**{k:np.nanmean(v) for k,v in d.items() if k!='pick'}))
 with open(out/'table.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'checks.json').write_text(json.dumps(checks,indent=2));return rows,checks
if __name__=='__main__':print(diagnose(Path('night/runs/3072'),Path('night/models/raw/first.npz'),Path('night/abl/out'))[1])
