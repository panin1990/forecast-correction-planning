from trial import *
from scipy.stats import rankdata

def fast(x,g,actions):
 q=x[:,None,:];ds=[]
 for u in actions.transpose(2,0,1,3):
    left=q[:,:,0]<112;q=np.clip(q+5*u,21,203);a,b=q.transpose(2,0,1);closed=(b<33.25)|(b>64.75);a[left&closed&(a>100)]=99.5;a[~left&closed&(a<124)]=124.5
    ds.append(np.linalg.norm(q-g[:,None],axis=2))
 return np.minimum.reduce(ds),q

def check(name):
 rows=[];pooled=[];anyhit=np.zeros((600,4),bool)
 for t in range(6):
    z=np.load(runs/name/f's{t}.npz');ids=z['ids'];i,k=np.where(ids>=0);_,index=np.unique(ids[i,k],return_index=True);i,k=i[index],k[index];assert np.array_equal(ids[i,k],np.arange(len(i)))
    a=c.actions(126000+t,600*64).reshape(600,64,25,2)[i];d,end=fast(z['paths'][i,k,0],z['xy'][i,1],a);covered=(d<16).any(1);sc=z['scores'];pick=sc.argmin(2);s=rankdata(sc,axis=-1)-32.5;r=rankdata(d,axis=-1)-32.5
    rho=(s*r[:,None]).sum(2)/np.maximum(np.linalg.norm(s,axis=2)*np.linalg.norm(r,axis=1)[:,None],1e-10);chosen=d[np.arange(len(i))[:,None],pick];regret=(chosen-d.min(1)[:,None])/np.maximum(np.ptp(d,axis=1)[:,None],1e-10)
    pooled.append((covered,chosen,rho,regret))
    for j in range(4):
        live=ids[:,j]>=0;ix=ids[live,j];h=chosen[ix,j]<16;anyhit[live,j]|=covered[ix];assert np.array_equal(h,z['hit'][live,j]);assert np.array_equal(end[ix,pick[ix,j]],z['paths'][live,j,-1]);rows.append([name,t+1,'ABCD'[j],len(ix),covered[ix].sum(),h.sum(),rho[ix,j].mean(),regret[ix,j].mean(),anyhit[:,j].sum()])
 covered,chosen,rho,regret=[np.concatenate(arr) for arr in zip(*pooled)]
 for j in range(4):rows.append([name,'shared','ABCD'[j],len(covered),covered.sum(),(chosen[:,j]<16).sum(),rho[:,j].mean(),regret[:,j].mean(),'-'])
 return rows
if __name__=='__main__':
 with open(runs/'opportunities.csv','w') as out:
    w=csv.writer(out);w.writerow('model stage policy states covered picked_hit spearman regret tasks_ever_covered'.split())
    for name in ['3073','3074','3072','lewm']:w.writerows(check(name))
