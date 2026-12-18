from measure import *
import ast
out=root/'geometry';out.mkdir(exist_ok=True)
def free(x):return (x[...,0]<=100)|(x[...,0]>=124)|((x[...,1]>=33.25)&(x[...,1]<=64.75))
def geo(a,b):
 rev=(a[...,0]>b[...,0])[...,None];p,q=np.where(rev,b,a),np.where(rev,a,b);x,y=p.T;u,w=q.T
 length=np.hypot(u-x,w-y);cross=(x<124)&(u>100);dx=np.maximum(u-x,1e-12)
 def vis(x,y,u,w):
    for c0 in [100,124]:
        val=y+(w-y)*(c0-x)/np.maximum(u-x,1e-12);yield (x>=c0)|(u<=c0)|((val>=33.25-1e-9)&(val<=64.75+1e-9))
 valid=np.logical_and.reduce(list(vis(x,y,u,w)));d=np.where(valid,length,np.inf)
 for h in (33.25,64.75):
    for c0 in [100,124]:
        ok=(x<=c0)&(c0<=u)&np.logical_and.reduce(list(vis(x,y,c0,h)))&np.logical_and.reduce(list(vis(c0,h,u,w)))
        d=np.minimum(d,np.where(ok,np.hypot(c0-x,h-y)+np.hypot(u-c0,w-h),np.inf))
    d=np.minimum(d,np.where((x<=100)&(u>=124),np.hypot(100-x,h-y)+24+np.hypot(u-124,w-h),np.inf))
 assert np.isfinite(d).all();return d

def upstream():
 # Use only the reviewed math definitions; skip package/model imports and dataset I/O.
 src=root/'upstream_sfa/pfi/sfa.py';tree=ast.parse(src.read_text());tree.body=[q for q in tree.body if getattr(q,'name','') in ['temporal_pairs','SlowBasis','install_sfa_cost']];env=dict(torch=torch,np=np);exec(compile(tree,str(src),'exec'),env);return env
@torch.inference_mode()
def calibrate(m):
 actions=c.actions(0,4000).reshape(1000,100,2);zs=[];frames=[];states=[]
 for j in range(1000):
    e=scene(52000+j);states.append(e._get_obs().numpy());
    for t in range(20):
        frames.append(e.render())
        for a in actions[j,t*5:t*5+5]:e.step(a)
    if len(frames)>=160:zs.append(c.encode(m,frames));frames=[]
 z=torch.cat(zs);ep=np.repeat(np.arange(1000),20);step=np.tile(np.arange(20)*5,1000);basis=upstream()['SlowBasis'](z,ep,step,5);P=basis.projector(2);assert basis.n_pairs==19000
 dz=z.double().reshape(1000,20,-1).diff(dim=1).flatten(0,1);V=basis.V;assert torch.allclose((dz@V).T@(dz@V)/19000,torch.diag(basis.lam),atol=1e-7)
 diff=z[:100]-z[100:200];assert torch.allclose((diff@P).square().sum(1).double(),((diff.double()@V)**2*(basis.lam[0]/basis.lam)**2).sum(1),rtol=1e-5)
 np.savez(out/'basis',z=z,states=states,P=P,lam=basis.lam,V=V);print('basis',P.shape,basis.n_pairs,basis.lam[:5]);return P
@torch.inference_mode()
def grid(m,P):
 x=np.stack(np.meshgrid(*[np.arange(21,204,4)]*2),-1).reshape(-1,2);x=x[free(x)];e=scene(54000);z=c.encode(m,[e._render_frame(torch.tensor(a,dtype=torch.float32)).permute(1,2,0).numpy() for a in x]);i,j=np.triu_indices(len(x),1);d=geo(x[i],x[j]);bins=(d//10).astype(int);n=np.bincount(bins);data=[10*np.arange(len(n))+5,n];print('grid',len(x),len(d))
 for v0 in [z,z@P]:
    a=torch.cdist(v0.double(),v0.double()).numpy()[i,j];means=np.bincount(bins,a)/n;data.append(means);print('p50,p90,rho,rho125',*[data[0][np.argmax(means>=q*means.max())] for q in [.5,.9]],rho(a,d),rho(a[d<=125],d[d<=125]))
 np.savetxt(out/'grid.csv',np.stack(data,1),delimiter=',',header='px,n,L2,SFA',comments='');np.savez(out/'grid',x=x,z=z)
if __name__=='__main__':
 torch.set_num_threads(1);m=s.load(device=c.device);P=calibrate(m);grid(m,P)
