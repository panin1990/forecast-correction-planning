import sys
sys.path.insert(0,'night/transfer')
from run_transfer import *
from scipy.stats import spearmanr
import csv
@torch.inference_mode()
def probe(name):
 torch.set_num_threads(1);m=tr.load(name)[0];r=np.random.default_rng(608891)
 xy=np.stack(np.meshgrid(*[np.arange(23,204,6)]*2),-1).reshape(-1,2).astype('f');xy=xy[(xy[:,0]<=100)|(xy[:,0]>=124)]
 order=r.permutation(len(xy));train=order[:len(xy)//2];test=order[len(train):];i,j=np.triu_indices(len(test),1);i=test[i];j=test[j];zs={};rows=[]
 for h in door:
    e=world(h,seed(h)+1000);z=np.concatenate([tr.c.encode(m,[render(e,p) for p in xy[t:t+32]]).numpy() for t in range(0,len(xy),32)]).astype(float);zs[h]=z
    d,_=measure(h,xy[i],xy[j]);dists=[]
    for u in (z,z@np.load(cache/f'{name}O_fit.npz')['P'],z@np.load(cache/f'{name}{h}_fit.npz')['P']):
        ds=np.concatenate([np.linalg.norm(u[i[l:l+2048]]-u[j[l:l+2048]],axis=1) for l in range(0,len(i),2048)])
        dists.append(spearmanr(d,ds).statistic)
    r2=[]
    for u in (zs['O'],z):
        x=u[train]-u[train].mean(0);y=xy[train].astype(float);w=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@(y-y.mean(0)));pred=(z[test]-u[train].mean(0))@w+y.mean(0);r2.append(1-((pred-xy[test])**2).sum()/((xy[test]-xy[test].mean(0))**2).sum())
    rows.append([name,h,len(test),*r2,*dists]);print(rows[-1]);tr.save(cache/f'{name}{h}_probe.npz',xy=xy,z=z,train=train,test=test)
 with open(root/f'encoder{name}.csv','w') as fp:
    w=csv.writer(fp);w.writerow('model map ntest R2_O R2_local rho_raw rho_O rho_local'.split());w.writerows(rows)
if __name__=='__main__':probe(sys.argv[1])
