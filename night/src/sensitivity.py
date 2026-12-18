from table import *
from scipy.special import logit

def compute():
 rows=[]
 for name in ['3073','3074','3072','lewm']:
    f=np.load(runs/name/'fit.npz');x=f['x'][512:];q=(x-f['u'])@f['w']+f['v'];y=f['y'][512:];h=np.load(runs/name/'s5.npz')['hit'].astype(float)
    for tag,fn in [('MSE',lambda d:np.mean(d**2,1)),('weighted',lambda d:np.sum((d@f['P'])**2,1))]:
        a=fn(x-y);b=fn(q-y);v=b-a;idx=draws(128);ch=(b[idx].mean(1)/a[idx].mean(1)-1)*100
        for k,row in [('diff',interval(v)),('relative_pct',[(b.mean()/a.mean()-1)*100,*np.percentile(ch,[2.5,97.5])]),('wins',interval(v<0))]:rows.append([name,tag,k,*row])
    idx=draws(600);r=h[idx].mean(1);p=h.mean(0)
    for label,fn in [('logOR',logit),('logRR',np.log),('risk',lambda v:v)]:
        coef=np.array([1,-1,-1,1]);v=fn(r)@coef;rows.append([name,'interaction',label,fn(p)@coef,*np.percentile(v,[2.5,97.5])])
    d=np.load(runs/name/'s0.npz');q=d['p'];proj=(q-f['u'])@f['w']+f['v'];g=d['g'][:,None];ds=[v for v in (q-g,proj-g)];sc=np.stack([np.sum(a.astype(float)**2,2) for a in [*ds,*(v.astype(float)@f['P'].astype(float) for v in ds)]],1)
    assert np.max(np.abs(sc-d['scores'])/(1+np.abs(sc)))<1e-4
    rows.append([name,'first','changed_64bit',int(np.sum(sc.argmin(2)!=d['picks'])),'',''])
 with open(runs/'sensitivity.csv','w') as out:
    w=csv.writer(out);w.writerow('model family measure estimate lo hi'.split());w.writerows(rows)
if __name__=='__main__':compute()
