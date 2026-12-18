from run_final import *
import csv, gzip, sys
from itertools import combinations
methods=['A','B','C','D','E25','Emin','xy25','xyGrid','xyMin']
def rho(x,y):
 def ranks(z):
    _,i,n=np.unique(z,return_inverse=True,return_counts=True);return (n.cumsum()-(n+1)/2)[i]-(len(z)-1)/2
 a,b=ranks(x),ranks(y);den=np.linalg.norm(a)*np.linalg.norm(b);return a@b/den if den else np.nan

def latent(x,y,v):
 def ms(q):return (q*q).mean((0,2))
 e=x-y;a=x-x.mean(0);b=y-y.mean(0);cross=(a*b).mean((0,2));sp=ms(a);truth=ms(b)
 return dict(mse=ms(e),common=(e.mean(0)**2).mean(-1),center=ms(a-b),spread=sp,realspread=truth,meanDist=ms(x-v),slope=cross/truth,cos=cross/np.sqrt(sp*truth))

def estimate(x,task,n):
 count=np.zeros((n,x.shape[1]));tot=count.copy();np.add.at(tot,task,np.nan_to_num(x));np.add.at(count,task,np.isfinite(x));ids=np.random.default_rng(81027).integers(n,size=(5000,n));weights=np.stack([np.bincount(j,minlength=n) for j in ids]).astype(float)
 with np.errstate(invalid='ignore',divide='ignore'):return tot.sum(0)/count.sum(0),(weights@tot)/(weights@count)

def paired(rows,task,n,tag,folder):
 keys=list(rows[0]);x=np.array([[r[k] for k in keys] for r in rows],float);assert not np.isinf(x).any();means,boots=estimate(x,task,n);idx=dict(zip(keys,range(len(keys))))
 with open(folder/(tag+'.csv'),'w') as f:
    w=csv.writer(f);w.writerow(['task']+keys);w.writerows([i,*r] for i,r in zip(task,x))
 with open(folder/(tag+'_ci.csv'),'w') as f:
    w=csv.writer(f);w.writerow(['metric','mean','lo','hi','states','clusters'])
    def save(label,m,b,i):
        good=np.isfinite(x[:,i]);w.writerow([label,m,*np.nanpercentile(b,[2.5,97.5]),good.sum(),len(set(task[good]))])
    for i,k in enumerate(keys):
        save(k,means[i],boots[:,i],i);prefix,_,stat=k.partition('.')
        if prefix not in methods:continue
        for other in methods[:methods.index(prefix)]:
            comp=other+'.'+stat
            if comp not in idx:continue
            j=idx[comp];save(prefix+'-'+other+'.'+stat,means[i]-means[j],boots[:,i]-boots[:,j],i)

def one(r,stage,plan,folder,ep,write):
 with np.load(folder/f'obs{stage}/{r}.npz') as obs:y=obs['y'];xy=obs['xy'];d=obs['dist']
 i=int(plan['task'][r]);p=plan['p'][r];q=R(torch.tensor(p)).numpy();g=plan['g'][r];assert np.allclose(np.linalg.norm(xy[:,1:]-plan['goal'][r],axis=-1),d,atol=2e-5)
 lo=d.min(1);win=lo<16;cov=bool(win.any());grid=d[:,4::5].min(1);oracle=((torch.tensor(y)-torch.tensor(g))**2).sum(-1).numpy();scores0=np.vstack([plan['score'][r],oracle[:,-1],oracle.min(1),d[:,-1],grid,lo]);order=np.argsort(scores0,axis=1,kind='stable');pick=order[:,0];assert (pick[:4]==plan['pick'][r]).all()
 for j,a in enumerate(pick[:4]):
    if stage and ep['links'][i,j]!=r:continue
    if not stage:assert (xy[a]==ep['history'][i,j]).all() and win[a]==(ep['links'][i,j]<0)
    if stage or win[a]:assert ep['ends'][i,j]==d[a,np.argmax(d[a]<16) if win[a] else -1]
 row={'coverage':cov,'successes':win.sum(),'poolMin':lo.min(),'candidateMean':lo.mean()};errs=[]
 for key,t in zip(['A','B'],[p,q]):
    z=latent(t.astype(float),y.astype(float),v.numpy());assert np.allclose(z['mse'],z['common']+z['center']);err=((t.astype(float)-y)**2).mean(2);errs.append(err)
    for h in range(5):
        for metric,val in z.items():row[f'{key}.{metric}{5*h+5}']=val[h]
        for j,a in enumerate(pick[:4]):row[f'{key}.on{methods[j]}_{5*h+5}']=err[a,h]
 for j,key in enumerate(methods):
    a=pick[j];delta=lo[a]-lo.min();rng=np.ptp(lo);ok=win[order[j]]
    metrics=dict(top1=ok[0],top5=ok[:5].any(),conditional=ok[0] if cov else np.nan,first=1+ok.argmax() if cov else np.nan,regret=delta,normalized=delta/rng if rng else 0,spearman=rho(scores0[j],lo),finalrho=rho(scores0[j],d[:,-1]),minpx=lo[a],terminalpx=d[a,-1]);row.update({key+'.'+k:value for k,value in metrics.items()})
    if j<4:
        for h in range(5):row[f'{key}.selected{(h+1)*5}']=errs[j%2][a,h]
 for a,b in combinations(range(4),2):
    x,z=pick[a],pick[b];key=methods[b]+methods[a];row.update({key+'.changed':x!=z,key+'.gain':win[z] and not win[x],key+'.loss':win[x] and not win[z],key+'.flip':win[x]!=win[z]})
 branches=''.join(k for j,k in enumerate(methods[:4]) if not stage or ep['links'][i,j]==r)
 for a in range(64):write([stage,r,i,branches,a,int(win[a]),lo[a],d[a,-1],grid[a],*scores0[:,a],*errs[0][a],*errs[1][a],*oracle[a]])
 return row

def run(name):
 folder=root/name;ep=dict(np.load(folder/'episodes.npz'));n=len(ep['hit']);rows=[]
 for h in ep['hit']:
    row={key+'.hit':hit for key,hit in zip(methods,h)}
    for a,b in combinations(range(4),2):
        key=methods[b]+methods[a];row.update({key+'.gain':h[b] and not h[a],key+'.loss':h[a] and not h[b],key+'.flip':h[a]!=h[b]})
    rows.append(row)
 paired(rows,np.arange(n),n,'full',folder)
 with gzip.open(folder/'candidates.csv.gz','wt') as f:
    w=csv.writer(f);w.writerow('stage row task branches candidate hit minpx finalpx gridpx'.split()+methods+[k+str(t) for k in ['MSEraw','MSEcorr','realScore'] for t in [5,10,15,20,25]])
    for stage in [0,1]:
        plan=dict(np.load(folder/f'plan{stage}.npz'));task=plan['task'];rows=[one(r,stage,plan,folder,ep,w.writerow) for r in range(len(task))]
        if stage:
            mask=np.isin(np.arange(len(rows)),ep['links'][:,:2]);paired([q for q,a in zip(rows,mask) if a],task[mask],n,'second',folder)
        paired(rows,task,n,'allsecond' if stage else 'first',folder)
 print('validated',name)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
