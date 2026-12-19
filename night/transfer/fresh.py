"""Independent first-decision checks: projected residual interventions, ranking, physical regret."""
from maps import *
from trial import c
from run_transfer import dynamics
from scipy.stats import rankdata
import csv

def metrics(name,h,w):
    z=np.load(cache/f'{name}{h}_0.npz');f=np.load(cache/f'{name}O_fit.npz');V=f['V'];W=(f['lam'][0]/f['lam'])**2;g=z['g'];p=z['p'].astype(float);xy=z['xy'];names=list(z['names']);picks=z['picks'];a=c.actions(seed(h)+100,600*64).reshape(600,64,25,2)
    end,_=dynamics(h,xy[:,0],xy[:,1],a);ds,_=measure(h,end.reshape(-1,2),np.repeat(xy[:,1],64,0));ds=ds.reshape(600,64);reg=(ds-ds.min(1,keepdims=True))/np.ptp(ds,axis=1)[:,None];r=rankdata(ds,axis=1)
    x=(p-g[:,None])@V;u=(p-f['u'])@f['w']+f['v'];y=(u-g[:,None])@V;delta=y-x;shift=delta.mean(1,keepdims=True);sx=x*x@W;sy=y*y@W;total=sy-sx;total-=total.mean(1,keepdims=True)
    for k in range(1,5):
        a0=x[...,:k]**2@W[:k];b0=y[...,:k]**2@W[:k];change=b0-a0;change-=change.mean(1,keepdims=True)
        residual=np.linalg.norm(change-total)/np.linalg.norm(total)
        w.writerow([name,h,'mass'+str(k),a0.sum()/sx.sum(),b0.sum()/sy.sum(),residual,'','','',''])
    for label,s in [('A',((p-g[:,None])**2).sum(-1)),('BO',((u-g[:,None])**2).sum(-1)),('CO',sx),('DOO',sy),('shift',(x+shift)**2@W),('contrast',(y-shift)**2@W),('top4',sx-a0+b0),('rest4',sy-b0+a0),('trunc',a0),('both',b0)]:
        pick=s.argmin(1);idx=np.arange(len(pick));ranks=rankdata(s,axis=1);rho=((ranks-32.5)*(r-32.5)).sum(1)/np.maximum(np.linalg.norm(ranks-32.5,axis=1)*np.linalg.norm(r-32.5,axis=1),1e-14)
        disagree=int(sum(picks[:,names.index(label)]!=pick)) if label in names else ''
        w.writerow([name,h,label,'','','',np.mean(pick==sy.argmin(1)),rho.mean(),reg[idx,pick].mean(),disagree])
    # In-sample direct regression on 512 training pairs; test numerical equality only on new forecast candidates.
    X=(f['x']-f['u']).astype(float);Y=(f['y']-f['v']).astype(float);T=V[:,:4];B=np.linalg.solve(X.T@X+np.eye(192)*float(np.float32(.01)),X.T@(Y@T));direct=(p-f['u'])@B+(f['v']-g[:,None])@T
    print(name,h,'max direct−fp32',np.max(abs(direct-y[...,:4])),'choice flips',sum((sx-a0+direct**2@W[:4]).argmin(1)!=(sx-a0+b0).argmin(1)))
if __name__=='__main__':
 with open(root/'fresh.csv','w') as fp:
    w=csv.writer(fp);w.writerow('model map arm raw_share corrected_share residual_relative_rms agreement_DOO rho regret mismatch'.split())
    for n in ('3073','3074'):
        for h in door:metrics(n,h,w)
