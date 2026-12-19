"""Offline part of night/spectral/DESIGN.md on the shared first-decision banks (s0: 600 tasks x 64 proposals).
Models: night 3072/3073/3074 with their own R and SFA basis; '3072h' = 3072 banks and R scored with the
historical 3072 basis final/geometry/basis.npz (separate positive control). Distances: visibility-graph
geodesic (night/audit/geo_check.py) of the model-free replay night/models/raw/first.npz. Descriptive only.
CPU numpy, one BLAS thread, run from gap/public:
  VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 15 ../../../.pilot-env/bin/python night/spectral/offline.py
"""
import sys,csv,resource,subprocess,numpy as np
from scipy.stats import rankdata
sys.path[:0]=['night/spectral','night/audit']
from grid import grid,betas,root
from geo_check import geodesic

MODELS=['3072h','3072','3073','3074'];N=600;CH=100;K=4;NP=20

def pressure():
    assert subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()==b'1','memory pressure'

def write(name,head,rows):
    with open(root/f'offline_{name}.csv','w') as o:w=csv.writer(o);w.writerow(head.split());w.writerows(rows)

def ridge(x,y):  # trial.fit in double
    u=x.mean(0);v=y.mean(0);g=x-u;return dict(u=u,v=v,w=np.linalg.solve(g.T@g+.01*np.eye(g.shape[1]),g.T@(y-v)))

def pr(v):
    p=v/v.sum();return v.sum()**2/(v*v).sum(),-(p*np.log(p)).sum()

def rho(cost,R):  # Spearman within each bank against centred geodesic ranks, as audit/candidates.py
    c=rankdata(cost,axis=1)-32.5;return (c*R).sum(1)/np.linalg.norm(c,axis=1)/np.linalg.norm(R,axis=1)

def label(key):return [str(x) for x in key]

def permuted(xx,yy,w,pi):
    # Same spectrum on permuted modes: mode i gets weight w[pi[i]]. Heavy = k largest permuted weights.
    wp=w[pi];h=np.argsort(-wp,kind='stable')[:K];u=xx@wp;t=yy@wp;s={('none',0):u,('full',0):t}
    r=np.cumsum(xx[...,h]*wp[h],-1);q=np.cumsum(yy[...,h]*wp[h],-1);rs=np.cumsum(xx[...,:K]*wp[:K],-1);qs=np.cumsum(yy[...,:K]*wp[:K],-1)
    for k in range(1,K+1):
        s['partial_heavy',k]=u-r[...,k-1]+q[...,k-1];s['partial_slow',k]=u-rs[...,k-1]+qs[...,k-1]
        s['trunc_heavy',k]=r[...,k-1];s['both_heavy',k]=q[...,k-1]
    return s

def data(name):
    base=name[:4];z=np.load(f'night/runs/{base}/fit.npz')
    f={k:z[k].astype(float) for k in ['u','v','w','V','lam']};Z=z['Z']
    if name=='3072h':h=np.load('final/geometry/basis.npz');f['V']=h['V'];f['lam']=h['lam'];Z=h['z']
    s0=dict(np.load(f'night/runs/{base}/s0.npz'));return f,ridge(z['x'][:512].astype(float),z['y'][:512].astype(float)),Z,s0,np.load(f'night/runs/{base}/real.npz')['y']

def analyse(name,D,R,hitd,perms):
    pressure();f,r,Z,s0,real=data(name);V,lam=f['V'],f['lam'];W=(lam[:,None]/lam[0])**(-betas);nb=len(betas)
    assert s0['p'].shape==(N,64,192) and np.array_equal(s0['ids'][:,0],np.arange(N))
    picks={};pick2={};rhos={};var=np.zeros((5,192));rmode=np.zeros((3,192))
    loo=np.zeros((4,nb,192));den=np.zeros(nb);pp={};pr_={}
    for b in range(0,N,CH):
        sl=slice(b,b+CH);p=s0['p'][sl].astype(float);g=s0['g'][sl].astype(float)[:,None];a=p-g
        c1=(p-f['u'])@f['w']+f['v']-g;c2=(p-r['u'])@r['w']+r['v']-g;zr=real[sl].astype(float)-g
        s=grid(a,c1,V,lam);s2=grid(a,c2,V,lam);x=a@V;y=c1@V;xr=zr@V;xx,yy,rr=x*x,y*y,xr*xr
        s['raw','real',0]=(zr*zr).sum(-1)
        for j,beta in enumerate(betas):s[beta,'real',0]=rr@W[:,j]
        if b==0:
            ident=permuted(xx,yy,W[:,-1],np.arange(192));b3=betas[-1]
            assert all(np.allclose(ident[kind,k],s[b3,kind.split('_')[0],k]) for kind,k in ident if kind!='partial_slow')
        for key,v in s.items():
            picks.setdefault(key,[]).append(v.argmin(1));rhos.setdefault(key,[]).append(rho(v,R[sl]))
            if key in s2:pick2.setdefault(key,[]).append(s2[key].argmin(1))
        for i,e in enumerate([x,y,xr]):var[i]+=((e-e.mean(1,keepdims=True))**2).sum((0,1))
        var[3]+=((x-xr)**2).sum((0,1));var[4]+=((y-xr)**2).sum((0,1))
        for i,e in enumerate([xx,yy,rr]):
            c=rankdata(e,axis=1)-32.5;Rb=R[sl][...,None];rmode[i]+=((c*Rb).sum(1)/np.linalg.norm(c,axis=1)/np.linalg.norm(Rb,axis=1)).sum(0)
        ar=np.arange(len(p))
        for j in range(nb):
            d=(yy-xx)*W[:,j];t=yy@W[:,j];win=t.argmin(1);L=t[...,None]-d
            loo[0,j]+=(L.argmin(1)!=win[:,None]).sum(0);loo[1,j]+=(L<L[ar,win][:,None]).sum(1).sum(0)
            cd=d-d.mean(1,keepdims=True);cw=cd[ar,win];loo[2,j]+=cw.sum(0);den[j]+=abs(cw).sum();loo[3,j]+=(cd*cd).sum((0,1))
            for m,pi in enumerate(perms):
                for key,v in permuted(xx,yy,W[:,j],pi).items():
                    pp.setdefault((j,m,key),[]).append(v.argmin(1));pr_.setdefault((j,m,key),[]).append(rho(v,R[sl]))
        del p,a,c1,c2,zr,s,s2,x,y,xr,xx,yy,rr
    cat=lambda d:{k:np.concatenate(v) for k,v in d.items()}
    picks,pick2,rhos,pp,pr_=map(cat,[picks,pick2,rhos,pp,pr_]);var/=N*64;rmode/=N
    ti=np.arange(N);nreg=lambda pk:(D[ti,pk]-D.min(1))/np.ptp(D,1)
    out=dict(grid=[],spectrum=[],pr=[],modes=[],perm=[],check=[])
    for key,pk in picks.items():
        ref=nreg(picks[key[0],'none',0]);e=nreg(pk);dd=e-ref;df=e-nreg(picks[key[0],'full',0])
        out['grid'].append([name,*label(key),e.mean(),e.std(ddof=1)/N**.5,dd.mean(),dd.std(ddof=1)/N**.5,df.mean(),df.std(ddof=1)/N**.5,D[ti,pk].mean(),rhos[key].mean(),int(hitd[ti,pk].sum()),(pk==pick2[key]).mean() if key in pick2 else ''])
    if name!='3072h':
        for j,key in enumerate([('raw','none',0),('raw','full',0),(2.,'none',0),(2.,'full',0)]):out['check'].append([name,'ABCD'[j],(picks[key]==s0['picks'][:,j]).mean(),rhos[key].mean(),nreg(picks[key]).mean()])
    for i in range(192):out['spectrum'].append([name,i,lam[i],*var[:,i],*rmode[:,i]])
    zc=Z.astype(float)@V;zv=zc.var(0);M=V
    for j,beta in enumerate(betas):
        w=W[:,j];op=np.linalg.eigvalsh((M*w)@M.T)
        for obj,v in [('weights',w),('operator',op),('var_raw',var[0]*w),('var_corr',var[1]*w),('var_real',var[2]*w),('err_raw',var[3]*w),('err_corr',var[4]*w),('calib_Z',zv*w)]:
            q,h=pr(v);out['pr'].append([name,beta,obj,q,h,np.exp(h)])
        tot=loo[3,j].sum()
        for i in range(192):out['modes'].append([name,beta,i,lam[i],w[i],loo[3,j,i]/tot,loo[0,j,i]/N,loo[1,j,i]/N,loo[2,j,i]/den[j],*rmode[:,i]])
    for (j,m,key),pk in pp.items():
        kind,k=key;ref=picks[betas[j],kind.split('_')[0],k]
        out['perm'].append([name,betas[j],m,kind,k,nreg(pk).mean(),D[ti,pk].mean(),pr_[j,m,key].mean(),(pk==ref).mean()])
    return out,f,r

def ridges(name,f,r,Vn):
    z=np.load(f'night/runs/{name[:4]}/fit.npz');x=z['x'].astype(float);y=z['y'].astype(float);rows=[]
    for q in 'uvw':rows.append([name,q+'_double_vs_fp32_relmax',192,abs(r[q]-z[q]).max()/abs(r[q]).max()])
    g=x[:512]-r['u'];A=g.T@g+.01*np.eye(192);xt,yt=x[512:],y[512:]
    for k in [1,2,3,4,192]:
        Vk=Vn[:,:k];direct=np.linalg.solve(A,g.T@((y[:512]-r['v'])@Vk));proj=r['w']@Vk
        rows.append([name,'direct_vs_projected_relmax',k,abs(direct-proj).max()/abs(proj).max()])
        rows.append([name,'double_vs_fp32_projected_relmax',k,abs(z['w'].astype(float)@Vk-proj).max()/abs(proj).max()])
        target=yt@Vk;pred=((xt-r['u'])@direct)+r['v']@Vk
        rows.append([name,'holdout_mse_raw',k,((xt@Vk-target)**2).mean()]);rows.append([name,'holdout_mse_corr',k,((pred-target)**2).mean()])
    return rows

def main():
    pressure();first=np.load('night/models/raw/first.npz');end=first['end'].astype(float);goal=first['xy'][:,1].astype(float)
    D=np.vstack([geodesic(e.reshape(-1,2),np.repeat(q,64,axis=0)).reshape(-1,64) for e,q in zip(np.split(end,20),np.split(goal,20))])
    assert np.isfinite(D).all() and (np.ptp(D,1)>0).all();R=rankdata(D,axis=1)-32.5;hitd=first['dist']<16
    rng=np.random.Generator(np.random.PCG64(311219));perms=[rng.permutation(192) for _ in range(NP)]
    res={k:[] for k in ['grid','spectrum','pr','modes','perm','check','ridge']};Vs={}
    for name in MODELS:
        out,f,r=analyse(name,D,R,hitd,perms);Vs[name]=f['V']
        for k,v in out.items():res[k]+=v
        res['ridge']+=ridges(name,f,r,f['V'])
        print(name,'done, peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,flush=True)
    basis=[]
    for k in [1,2,4,8,16,32]:
        qa=np.linalg.qr(Vs['3072h'][:,:k])[0];qb=np.linalg.qr(Vs['3072'][:,:k])[0];basis.append(['3072h_vs_3072',k,(np.linalg.svd(qa.T@qb,compute_uv=False)**2).mean(),k/192])
    write('grid','model beta kind k nregret nregret_se d_vs_none d_se d_vs_full dfull_se selected_geod rho hits agree_double_ridge',res['grid'])
    write('spectrum','model mode lam var_raw var_corr var_real err_raw err_corr rho_raw rho_corr rho_real',res['spectrum'])
    write('pr','model beta object pr entropy exp_entropy',res['pr'])
    write('modes','model beta mode lam weight dcost_var_share loo_winner_change loo_rank_of_winner signed_share rho_raw rho_corr rho_real',res['modes'])
    write('perm','model beta perm variant k nregret selected_geod rho agree_unpermuted',res['perm'])
    write('ridge','model quantity k value',res['ridge'])
    write('check','model arm agree_s0_picks rho nregret',res['check'])
    write('basis','pair k mean_cos2 random_expectation',basis)
    print('hits at first decision in replay:',int(hitd.sum()),'peak RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)

if __name__=='__main__':main()
