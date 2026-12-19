from grid import *
import csv
models=['3072h','3072','3073','3074']
with open(root/'crosscheck.csv','w') as fp:
 w=csv.writer(fp);w.writerow('model top1 top2 top3 top4 empirical4 mode1_energy mode1_additive flip1'.split())
 for n in models:
    s=n[:4];f=fitdata(s);z=np.load('final/geometry/basis.npz' if n.endswith('h') else f'night/runs/{s}/fit.npz');V=z['V'];a=(z['lam'][0]/z['lam'])**2;var=(z['z' if n.endswith('h') else 'Z'].astype(float)@V).var(0)*a;b=np.load(f'night/runs/{s}/s0.npz');p=b['p'];g=b['g'][:,None];energy=first=total=cov=flips=0
    for l in range(0,600,20):
        x=p[l:l+20].astype(float);y=(x-f['u'])@f['w']+f['v'];u=((x-g[l:l+20])@V)**2*a;t=((y-g[l:l+20])@V)**2*a;d=t-u;d-=d.mean(1,keepdims=True);v=d.sum(-1);energy+=(d*d).sum();first+=(d[...,0]**2).sum();cov+=(d[...,0]*v).sum();total+=(v*v).sum();flips+=sum(t.sum(-1).argmin(1)!=(u[...,0]+t[...,1:].sum(-1)).argmin(1))
    row=[*np.cumsum(a/a.sum())[:4],sum(var[:4])/var.sum(),first/energy,cov/total,flips/600];print(n,np.round(row,5));w.writerow([n,*row]);ref=next(r for r in csv.DictReader(open(root/'offline_modes.csv')) if r['model']==n and float(r['beta'])==2 and r['mode']=='0');assert np.isclose(float(ref['dcost_var_share']),row[-3]) and np.isclose(float(ref['loo_winner_change']),row[-1])
